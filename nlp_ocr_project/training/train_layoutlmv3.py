"""
LayoutLMv3 Fine-Tuning Pipeline
==============================
Trains and validates the microsoft/layoutlmv3-base model on the merged 
FUNSD + CORD dataset for structured key-value token extraction.

Supports:
  - Custom Multimodal Dataset loading: document page images, tokens,
    and 0-1000 scale normalised bounding boxes.
  - Evaluation metric: F1-score, precision, recall via the seqeval library.
  - HuggingFace Trainer with customizable learning configurations.
  - Checkpoint saving and training logs.

Author: NLP OCR Research Project
"""

import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import (
    LayoutLMv3Processor,
    LayoutLMv3ForTokenClassification,
    Trainer,
    TrainingArguments,
    default_data_collator
)
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "combined" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "models" / "layoutlmv3_checkpoint"
LOGS_DIR = PROJECT_ROOT / "results" / "logs"

# Ensure dirs exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


class CombinedDocumentDataset(Dataset):
    """Custom multimodal dataset for combined FUNSD + CORD document understanding."""

    def __init__(self, json_path: Path, processor: LayoutLMv3Processor, label_to_id: dict, max_length: int = 512):
        """Initialise Document Dataset.

        Args:
            json_path: Path to the split JSON file (train.json, val.json, test.json).
            processor: HuggingFace LayoutLMv3Processor.
            label_to_id: Dict mapping label strings to integer IDs.
            max_length: Maximum target sequence length (LayoutLMv3 default: 512).
        """
        with open(json_path, "r", encoding="utf-8") as f:
            self.samples = json.load(f)
            
        self.processor = processor
        self.label_to_id = label_to_id
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load page image
        img_path = PROJECT_ROOT / sample["image_path"]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = Image.new("RGB", (224, 224), color=(255, 255, 255))
            
        words = sample["words"]
        boxes = sample["boxes"]
        labels = sample["labels"]
        
        # Clip words/boxes/labels length to prevent processor crashing on extremely long receipts
        if len(words) > 350:
            words = words[:350]
            boxes = boxes[:350]
            labels = labels[:350]
            
        # Encode features
        encoding = self.processor(
            image,
            words,
            boxes=boxes,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Get word-to-token map
        word_ids = encoding.word_ids(batch_index=0)
        
        # Re-align word-level labels to token-level (since word can split to sub-tokens)
        token_labels = []
        for word_id in word_ids:
            if word_id is None:
                token_labels.append(-100)  # Ignore index
            else:
                label_str = labels[word_id]
                label_id = self.label_to_id.get(label_str, 0)
                # Keep B- label for first token of word, and I- label for subsequent sub-tokens if IOB2
                # In basic implementation, we can map both to the label ID
                token_labels.append(label_id)
                
        # Squeeze dimensions so standard collators work properly
        item = {key: val.squeeze() for key, val in encoding.items()}
        item["labels"] = torch.tensor(token_labels)
        
        return item


def main():
    parser = argparse.ArgumentParser(description="LayoutLMv3 Fine-Tuning Pipeline")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs (default: 3)")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size per device (default: 2)")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate (default: 2e-5)")
    parser.add_argument("--dry_run", action="store_true", help="Run in fast dry-run mode for verification")
    args = parser.parse_args()

    print("=" * 60)
    print("STARTING LayoutLMv3 FINE-TUNING PIPELINE")
    print("=" * 60)
    
    # 1. Labels mapping
    label_list = [
        "O",
        "B-QUESTION", "I-QUESTION",
        "B-ANSWER", "I-ANSWER",
        "B-HEADER", "I-HEADER"
    ]
    id2label = {i: l for i, l in enumerate(label_list)}
    label2id = {l: i for i, l in enumerate(label_list)}
    
    # 2. Load model and processor
    model_checkpoint = "microsoft/layoutlmv3-base"
    print(f"Loading model components from Hub: '{model_checkpoint}'...")
    processor = LayoutLMv3Processor.from_pretrained(model_checkpoint, apply_ocr=False, use_fast=True)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        model_checkpoint,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id
    )
    
    # 3. Instantiate datasets
    train_json = DATA_DIR / "train.json"
    val_json = DATA_DIR / "val.json"
    
    if not train_json.exists() or not val_json.exists():
        print(f"[ERROR] Processed data paths do not exist. Please run preprocessing first.")
        sys.exit(1)
        
    print("Instantiating datasets...")
    train_dataset = CombinedDocumentDataset(train_json, processor, label2id)
    val_dataset = CombinedDocumentDataset(val_json, processor, label2id)
    
    if args.dry_run:
        print("[DRY RUN] Slicing datasets to 2 samples for instant execution...")
        train_dataset.samples = train_dataset.samples[:2]
        val_dataset.samples = val_dataset.samples[:2]
        
    print(f"  Train samples: {len(train_dataset):,}")
    print(f"  Val samples:   {len(val_dataset):,}")
    
    # 4. Metrics callback
    def compute_metrics(p):
        predictions, labels = p
        predictions = np.argmax(predictions, axis=2)
        
        # Remove ignored index -100
        true_predictions = [
            [id2label[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [id2label[l] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        
        return {
            "precision": precision_score(true_labels, true_predictions),
            "recall": recall_score(true_labels, true_predictions),
            "f1": f1_score(true_labels, true_predictions)
        }

    # 5. Define TrainingArguments
    training_args = TrainingArguments(
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_strategy="steps",
        logging_steps=10,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        output_dir=str(OUTPUT_DIR),
        logging_dir=str(LOGS_DIR),
        fp16=torch.cuda.is_available(),
        report_to="none"
    )
    
    # 6. Define Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=processor.tokenizer,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics
    )
    
    # 7. Execute training
    print("Beginning LayoutLMv3 model training...")
    trainer.train()
    
    # 8. Save model and processor
    print("Training finished! Saving fine-tuned checkpoint...")
    trainer.save_model(str(OUTPUT_DIR))
    processor.save_pretrained(str(OUTPUT_DIR))
    print(f"Fine-tuned model checkpoint saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
