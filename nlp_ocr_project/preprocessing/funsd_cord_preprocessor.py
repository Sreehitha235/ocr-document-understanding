"""
FUNSD and CORD Dataset Merger & Preprocessor
============================================
Parses annotations from FUNSD and CORD, normalises bounding boxes to the [0, 1000] scale,
maps labels to a unified key-value extraction IOB2 format (QUESTION, ANSWER, HEADER, O),
merges the two datasets, splits into 80/10/10, and outputs a clean JSON/CSV format for LayoutLMv3.

Unified Label Mapping:
  - FUNSD: "question" -> QUESTION, "answer" -> ANSWER, "header" -> HEADER, "other" -> O
  - CORD: Key-like fields (e.g., menu.nm) -> QUESTION, Value-like fields (e.g., menu.price, menu.cnt, total.*) -> ANSWER, header-like -> HEADER, others -> O

Author: NLP OCR Research Project
"""

import os
import json
import random
import csv
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT.parent / "Datasets"
FUNSD_DIR = DATASETS_DIR / "Fundy"
CORD_DIR = DATASETS_DIR / "Cord"
OUTPUT_DIR = PROJECT_ROOT / "data" / "combined" / "processed"

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_box(box, width, height):
    """Normalize bounding box to 0-1000 scale."""
    x0, y0, x1, y1 = box
    x0 = int(max(0, min(1000, (x0 / width) * 1000)))
    y0 = int(max(0, min(1000, (y0 / height) * 1000)))
    x1 = int(max(0, min(1000, (x1 / width) * 1000)))
    y1 = int(max(0, min(1000, (y1 / height) * 1000)))
    # Ensure x0 <= x1 and y0 <= y1
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def convert_quad_to_box(quad):
    """Convert CORD quad dictionary (x1, y1, x2, y2, x3, y3, x4, y4) to [x0, y0, x1, y1] box."""
    xs = [quad.get("x1", 0), quad.get("x2", 0), quad.get("x3", 0), quad.get("x4", 0)]
    ys = [quad.get("y1", 0), quad.get("y2", 0), quad.get("y3", 0), quad.get("y4", 0)]
    return [min(xs), min(ys), max(xs), max(ys)]


def map_funsd_label(label):
    """Map FUNSD label to unified classification."""
    label = label.lower()
    if label == "question":
        return "QUESTION"
    elif label == "answer":
        return "ANSWER"
    elif label == "header":
        return "HEADER"
    else:
        return "O"


def map_cord_label(category):
    """Map CORD category to unified key-value classification."""
    category = category.lower()
    if "nm" in category or "name" in category or "key" in category:
        return "QUESTION"
    elif "price" in category or "cnt" in category or "count" in category or "val" in category or "total" in category or "discount" in category:
        return "ANSWER"
    elif "brand" in category or "header" in category or "title" in category:
        return "HEADER"
    else:
        return "O"


def process_funsd():
    """Process FUNSD files (both training and testing split)."""
    samples = []
    
    # We will search in both 'training_data' and 'testing_data' if they exist
    for split_dir_name in ["training_data", "testing_data"]:
        split_dir = FUNSD_DIR / split_dir_name
        if not split_dir.exists():
            continue
        
        ann_dir = split_dir / "annotations"
        img_dir = split_dir / "images"
        
        if not ann_dir.exists() or not img_dir.exists():
            continue
            
        print(f"Processing FUNSD split: {split_dir_name}...")
        for ann_path in tqdm(list(ann_dir.glob("*.json"))):
            img_path = img_dir / f"{ann_path.stem}.png"
            if not img_path.exists():
                # Try .jpg or other extensions just in case
                img_path = img_dir / f"{ann_path.stem}.jpg"
                if not img_path.exists():
                    continue
            
            # Load image dimensions
            try:
                with Image.open(img_path) as img:
                    width, height = img.size
            except Exception:
                continue
                
            with open(ann_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                
            words_list = []
            boxes_list = []
            labels_list = []
            
            for item in data.get("form", []):
                label = map_funsd_label(item.get("label", "other"))
                
                # Each form item has structural words
                words = item.get("words", [])
                if not words:
                    # Fallback to main box if no words are listed
                    box = normalize_box(item.get("box", [0, 0, 0, 0]), width, height)
                    words_list.append(item.get("text", ""))
                    boxes_list.append(box)
                    # IOB2 tagging
                    labels_list.append(f"B-{label}" if label != "O" else "O")
                else:
                    for i, w in enumerate(words):
                        text = w.get("text", "").strip()
                        if not text:
                            continue
                        box = normalize_box(w.get("box", [0, 0, 0, 0]), width, height)
                        words_list.append(text)
                        boxes_list.append(box)
                        
                        if label == "O":
                            labels_list.append("O")
                        else:
                            prefix = "B-" if i == 0 else "I-"
                            labels_list.append(f"{prefix}{label}")
            
            if words_list:
                samples.append({
                    "image_path": str(img_path),
                    "source": "FUNSD",
                    "width": width,
                    "height": height,
                    "words": words_list,
                    "boxes": boxes_list,
                    "labels": labels_list
                })
                
    return samples


def process_cord():
    """Process CORD files (train, test, and dev if available)."""
    samples = []
    
    # We will search CORD directories
    for split_dir_name in ["train", "test", "dev"]:
        split_dir = CORD_DIR / split_dir_name
        if not split_dir.exists():
            continue
            
        json_dir = split_dir / "json"
        img_dir = split_dir / "image"
        
        if not json_dir.exists() or not img_dir.exists():
            continue
            
        print(f"Processing CORD split: {split_dir_name}...")
        for ann_path in tqdm(list(json_dir.glob("*.json"))):
            img_path = img_dir / f"{ann_path.stem}.png"
            if not img_path.exists():
                img_path = img_dir / f"{ann_path.stem}.jpg"
                if not img_path.exists():
                    continue
                    
            try:
                with Image.open(img_path) as img:
                    width, height = img.size
            except Exception:
                continue
                
            with open(ann_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                
            words_list = []
            boxes_list = []
            labels_list = []
            
            # CORD has two main sections: valid_line and dontcare
            valid_lines = data.get("valid_line", [])
            for item in valid_lines:
                category = item.get("category", "other")
                label = map_cord_label(category)
                
                words = item.get("words", [])
                for i, w in enumerate(words):
                    text = w.get("text", "").strip()
                    if not text:
                        continue
                    # CORD uses "quad" dictionaries
                    quad = w.get("quad", {})
                    box = convert_quad_to_box(quad)
                    box = normalize_box(box, width, height)
                    
                    words_list.append(text)
                    boxes_list.append(box)
                    
                    if label == "O":
                        labels_list.append("O")
                    else:
                        prefix = "B-" if i == 0 else "I-"
                        labels_list.append(f"{prefix}{label}")
                        
            if words_list:
                samples.append({
                    "image_path": str(img_path),
                    "source": "CORD",
                    "width": width,
                    "height": height,
                    "words": words_list,
                    "boxes": boxes_list,
                    "labels": labels_list
                })
                
    return samples


def main():
    print("=" * 60)
    print("FUNSD & CORD DATASET MERGER & PREPROCESSOR")
    print("=" * 60)
    
    # 1. Process FUNSD
    funsd_samples = process_funsd()
    print(f"Loaded {len(funsd_samples):,} samples from FUNSD.")
    
    # 2. Process CORD
    cord_samples = process_cord()
    print(f"Loaded {len(cord_samples):,} samples from CORD.")
    
    all_samples = funsd_samples + cord_samples
    print(f"Merged total: {len(all_samples):,} samples.")
    
    if not all_samples:
        print("[ERROR] No samples loaded. Check dataset paths.")
        return
        
    # Shuffle and split 80/10/10
    random.shuffle(all_samples)
    
    n = len(all_samples)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    
    train_samples = all_samples[:n_train]
    val_samples = all_samples[n_train:n_train + n_val]
    test_samples = all_samples[n_train + n_val:]
    
    print(f"\nSplits created:")
    print(f"  Train: {len(train_samples):,}")
    print(f"  Val:   {len(val_samples):,}")
    print(f"  Test:  {len(test_samples):,}")
    
    # Create final directory for processed images
    images_output_dir = OUTPUT_DIR / "images"
    images_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the processed data
    splits = {
        "train": train_samples,
        "val": val_samples,
        "test": test_samples
    }
    
    for split_name, split_data in splits.items():
        processed_data = []
        for idx, sample in enumerate(tqdm(split_data, desc=f"Saving {split_name} split")):
            src_img_path = Path(sample["image_path"])
            dst_img_name = f"{sample['source'].lower()}_{split_name}_{idx:06d}{src_img_path.suffix}"
            dst_img_path = images_output_dir / dst_img_name
            
            # Copy or save image
            try:
                with Image.open(src_img_path) as img:
                    img.save(dst_img_path)
            except Exception as e:
                print(f"Error copying image {src_img_path}: {e}")
                continue
                
            processed_data.append({
                "image_path": str(dst_img_path.relative_to(PROJECT_ROOT)),
                "source": sample["source"],
                "width": sample["width"],
                "height": sample["height"],
                "words": sample["words"],
                "boxes": sample["boxes"],
                "labels": sample["labels"]
            })
            
        with open(OUTPUT_DIR / f"{split_name}.json", "w", encoding="utf-8") as f:
            json.dump(processed_data, f, indent=2)
            
    # Save a CSV manifest for general reference
    manifest_path = OUTPUT_DIR / "combined_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "source", "num_words", "split"])
        for split_name, split_data in splits.items():
            for sample in split_data:
                writer.writerow([sample["image_path"], sample["source"], len(sample["words"]), split_name])
                
    print(f"\nManifest saved to {manifest_path}")
    print("=" * 60)
    print("PREPROCESSING FOR FUNSD/CORD COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
