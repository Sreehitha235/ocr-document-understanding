"""
IAM Handwriting Dataset Preprocessor
=====================================
Loads IAM line images and ground-truth transcriptions,
resizes images to 384×384 for TrOCR, normalises pixel values,
splits into train/val/test, and saves as HuggingFace Dataset + CSV manifest.

Author: NLP OCR Research Project
"""

import os
import sys
import csv
import random
import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
DATASET_ROOT = PROJECT_ROOT.parent / "Datasets" / "IAM_export"
OUTPUT_DIR = PROJECT_ROOT / "data" / "iam" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"


def _load_annotations(split_dir: Path):
    """Load annotation file and return list of (image_path, text) tuples.

    The IAM export annotation format is:
        <filename>\\t<transcription>
    One entry per line.

    Args:
        split_dir: Path to split directory (train / validation / test).

    Returns:
        List of (absolute_image_path, ground_truth_text) tuples.
    """
    ann_path = split_dir / "annotations.txt"
    if not ann_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {ann_path}")

    image_dir = split_dir / "images"
    samples = []
    with open(ann_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            # Split on first tab only — transcription may contain tabs
            parts = line.split("\t", maxsplit=1)
            if len(parts) != 2:
                continue
            fname, text = parts
            img_path = image_dir / fname
            if img_path.exists():
                samples.append((str(img_path), text))
    return samples


def _resize_and_normalise(image_path: str, target_size: int = 384):
    """Read an image, resize to target_size×target_size, return numpy array.

    Pixel values are normalised to [0, 1] range (further normalisation
    with mean=0.5, std=0.5 is applied at training time by TrOCR processor).

    Args:
        image_path: Absolute path to the .png image.
        target_size: Desired square dimension (default 384 for TrOCR).

    Returns:
        PIL.Image in RGB mode, resized.
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize((target_size, target_size), Image.LANCZOS)
    return img


def _split_data(samples, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """Split samples into train / val / test sets.

    Args:
        samples: Full list of (image_path, text) tuples.
        train_ratio: Fraction for training (default 0.8).
        val_ratio: Fraction for validation (default 0.1).
        test_ratio: Fraction for testing (default 0.1).

    Returns:
        Tuple of (train_samples, val_samples, test_samples).
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"
    random.shuffle(samples)
    n = len(samples)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return samples[:n_train], samples[n_train:n_train + n_val], samples[n_train + n_val:]


def _save_split(samples, split_name: str, output_dir: Path, target_size: int = 384):
    """Process and save a single split to disk.

    Creates:
        - <output_dir>/<split_name>/images/ — resized PNG images
        - <output_dir>/<split_name>/metadata.csv — image_path, ground_truth_text
        - <output_dir>/<split_name>/dataset_info.json — basic stats

    Args:
        samples: List of (original_image_path, text) tuples.
        split_name: One of 'train', 'val', 'test'.
        output_dir: Root processed output directory.
        target_size: Image resize dimension.
    """
    split_dir = output_dir / split_name
    images_dir = split_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    csv_path = split_dir / "metadata.csv"
    text_lengths = []

    with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["image_path", "ground_truth_text"])

        for idx, (src_path, text) in enumerate(tqdm(samples, desc=f"Processing {split_name}")):
            try:
                img = _resize_and_normalise(src_path, target_size)
                dst_fname = f"{idx:06d}.png"
                dst_path = images_dir / dst_fname
                img.save(dst_path)
                writer.writerow([str(dst_path), text])
                text_lengths.append(len(text))
            except Exception as e:
                print(f"  [WARN] Skipping {src_path}: {e}")

    # Save dataset info JSON
    info = {
        "split": split_name,
        "num_samples": len(samples),
        "avg_text_length": float(np.mean(text_lengths)) if text_lengths else 0,
        "min_text_length": int(np.min(text_lengths)) if text_lengths else 0,
        "max_text_length": int(np.max(text_lengths)) if text_lengths else 0,
        "image_size": f"{target_size}x{target_size}",
    }
    with open(split_dir / "dataset_info.json", "w") as f:
        json.dump(info, f, indent=2)

    return info


def _visualise_samples(samples, num=3, save_path=None):
    """Display random samples with ground-truth text overlaid.

    Args:
        samples: List of (image_path, text) tuples.
        num: Number of samples to visualise.
        save_path: If provided, save figure to this path instead of showing.
    """
    indices = random.sample(range(len(samples)), min(num, len(samples)))
    fig, axes = plt.subplots(1, num, figsize=(6 * num, 6))
    if num == 1:
        axes = [axes]

    for ax, idx in zip(axes, indices):
        img_path, text = samples[idx]
        img = Image.open(img_path).convert("RGB")
        ax.imshow(img)
        # Wrap long text
        wrapped = "\n".join([text[i:i + 40] for i in range(0, len(text), 40)])
        ax.set_title(f"GT: {wrapped}", fontsize=10, pad=10)
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [INFO] Saved visualisation to {save_path}")
    plt.close(fig)


def main():
    """Main preprocessing pipeline for the IAM dataset."""
    print("=" * 60)
    print("IAM HANDWRITING DATASET PREPROCESSOR")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load all annotations from each pre-existing split
    # ------------------------------------------------------------------
    all_samples = []
    for split_name in ["train", "validation", "test"]:
        split_dir = DATASET_ROOT / split_name
        if split_dir.exists():
            samples = _load_annotations(split_dir)
            print(f"  Loaded {len(samples):,} samples from {split_name}")
            all_samples.extend(samples)
        else:
            print(f"  [WARN] Split directory not found: {split_dir}")

    print(f"\n  Total samples loaded: {len(all_samples):,}")

    if len(all_samples) == 0:
        print("  [ERROR] No samples found. Check dataset paths.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 2. Compute raw statistics
    # ------------------------------------------------------------------
    text_lengths = [len(t) for _, t in all_samples]
    print(f"\n  --- Raw Dataset Statistics ---")
    print(f"  Total samples       : {len(all_samples):,}")
    print(f"  Avg text length     : {np.mean(text_lengths):.1f} chars")
    print(f"  Min text length     : {np.min(text_lengths)}")
    print(f"  Max text length     : {np.max(text_lengths)}")
    print(f"  Std text length     : {np.std(text_lengths):.1f}")

    # ------------------------------------------------------------------
    # 3. Split 80/10/10
    # ------------------------------------------------------------------
    train_samples, val_samples, test_samples = _split_data(all_samples)
    print(f"\n  --- Splits (seed={SEED}) ---")
    print(f"  Train : {len(train_samples):,}")
    print(f"  Val   : {len(val_samples):,}")
    print(f"  Test  : {len(test_samples):,}")

    # ------------------------------------------------------------------
    # 4. Process and save each split
    # ------------------------------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, samples in [("train", train_samples), ("val", val_samples), ("test", test_samples)]:
        info = _save_split(samples, name, OUTPUT_DIR)
        print(f"  {name}: {info['num_samples']} samples, "
              f"avg_len={info['avg_text_length']:.1f}, "
              f"img_size={info['image_size']}")

    # ------------------------------------------------------------------
    # 5. Visualise 3 random samples
    # ------------------------------------------------------------------
    vis_path = RESULTS_DIR / "plots" / "iam_sample_visualisation.png"
    _visualise_samples(all_samples, num=3, save_path=str(vis_path))

    # ------------------------------------------------------------------
    # 6. Save combined CSV manifest
    # ------------------------------------------------------------------
    manifest_path = OUTPUT_DIR / "full_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "ground_truth_text", "split"])
        for s, name in [(train_samples, "train"), (val_samples, "val"), (test_samples, "test")]:
            for img_path, text in s:
                writer.writerow([img_path, text, name])
    print(f"\n  Full manifest saved to {manifest_path}")

    print("\n" + "=" * 60)
    print("IAM PREPROCESSING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
