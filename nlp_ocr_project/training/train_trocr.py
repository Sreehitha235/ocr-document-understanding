"""
TrOCR Fine-Tuning Pipeline
==========================
Trains and validates the microsoft/trocr-small-handwritten model on 
the processed IAM handwriting dataset. 

Key details:
  - Custom PyTorch Dataset for loading images + metadata.
  - Evaluation metric: Character Error Rate (CER) via the jiwer library.
  - HuggingFace Seq2SeqTrainer with appropriate hyperparameters (optimizer, learning rate, decay).
  - Checkpoint persistence and training metrics visualization.

Author: NLP OCR Research Project
"""

import os
import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator
)
import jiwer

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "iam" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "models" / "trocr_checkpoint"
LOGS_DIR = PROJECT_ROOT / "results" / "logs"

# Ensure output paths exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


class IAMDataset(Dataset):
    """Custom PyTorch dataset for IAM handwritten lines."""

    def __init__(self, metadata_path: Path, processor: TrOCRProcessor, max_target_length: int = 64):
        """Initialise IAM Dataset.

        Args:
            metadata_path: Path to the metadata CSV file.
            processor: HuggingFace TrOCRProcessor.
            max_target_length: Max tokens to pad/truncate for text decoder.
        """
        self.metadata = pd.read_csv(metadata_path)
        self.processor = processor
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        # Fetch image path and ground truth text
        img_path = self.metadata.iloc[idx]["image_path"]
        text = str(self.metadata.iloc[idx]["ground_truth_text"])
        
        # Load and convert image to RGB
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Fallback blank image
            image = Image.new("RGB", (384, 384), color=(255, 255, 255))
            
        # Process image using processor (resizes, normalises, extracts pixel_values)
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze()
        
        # Process label text
        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True
        ).input_ids
        
        # Replace pad_token_id with -100 to ignore padding in cross-entropy loss calculation
        labels = [label if label != self.processor.tokenizer.pad_token_id else -100 for label in labels]
        
        encoding = {
            "pixel_values": pixel_values,
            "labels": torch.tensor(labels)
        }
        
        return encoding


def main():
    parser = argparse.ArgumentParser(description="TrOCR Fine-Tuning Pipeline")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs (default: 3)")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size per device (default: 4)")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate (default: 5e-5)")
    parser.add_argument("--dry_run", action="store_true", help="Run in fast dry-run mode for verification")
    args = parser.parse_args()

    print("=" * 60)
    print("STARTING TrOCR FINE-TUNING PIPELINE")
    print("=" * 60)
    
    # 1. Load TrOCR components
    model_checkpoint = "microsoft/trocr-small-handwritten"
    print(f"Loading base model and processor from Hub: '{model_checkpoint}'...")
    processor = TrOCRProcessor.from_pretrained(model_checkpoint, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(model_checkpoint)
    
    # Configure model decoder details
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    
    # Sane beam search values
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.config.max_length = 64
    model.config.early_stopping = True
    model.config.no_repeat_ngram_size = 3
    model.config.length_penalty = 2.0
    model.config.num_beams = 4
    
    # 2. Instantiate datasets
    train_csv = DATA_DIR / "train" / "metadata.csv"
    val_csv = DATA_DIR / "val" / "metadata.csv"
    
    if not train_csv.exists() or not val_csv.exists():
        print(f"[ERROR] Processed data paths do not exist. Please run preprocessing first.")
        sys.exit(1)
        
    print("Instantiating datasets...")
    train_dataset = IAMDataset(train_csv, processor)
    val_dataset = IAMDataset(val_csv, processor)
    
    if args.dry_run:
        print("[DRY RUN] Slicing datasets to 2 samples for instant execution...")
        train_dataset.metadata = train_dataset.metadata.head(2)
        val_dataset.metadata = val_dataset.metadata.head(2)
        
    print(f"  Train samples: {len(train_dataset):,}")
    print(f"  Val samples:   {len(val_dataset):,}")
    
    # 3. Define metrics calculation
    cer_metric = jiwer.cer
    wer_metric = jiwer.wer
    
    def compute_metrics(pred):
        import difflib
        labels_ids = pred.label_ids
        pred_ids = pred.predictions
        
        # Decode pred_ids (replace -100)
        pred_ids = np.where(pred_ids != -100, pred_ids, processor.tokenizer.pad_token_id)
        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        
        # Decode label_ids (replace -100)
        labels_ids = np.where(labels_ids != -100, labels_ids, processor.tokenizer.pad_token_id)
        label_str = processor.batch_decode(labels_ids, skip_special_tokens=True)
        
        # Filter empty strings to prevent division errors in CER calculation
        cleaned_preds = []
        cleaned_labels = []
        for p, l in zip(pred_str, label_str):
            if l.strip():
                cleaned_preds.append(p)
                cleaned_labels.append(l)
                
        if not cleaned_labels:
            return {"cer": 0.0, "wer": 0.0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
            
        cer = cer_metric(cleaned_labels, cleaned_preds)
        wer = wer_metric(cleaned_labels, cleaned_preds)
        
        prec_list = []
        rec_list = []
        f1_list = []
        acc_list = []
        
        for p, r in zip(cleaned_preds, cleaned_labels):
            matcher = difflib.SequenceMatcher(None, r, p)
            matching_chars = sum(block.size for block in matcher.get_matching_blocks())
            n_ref = len(r)
            n_pred = len(p)
            
            p_val = matching_chars / n_pred if n_pred > 0 else 0.0
            r_val = matching_chars / n_ref if n_ref > 0 else 0.0
            f1_val = 2 * p_val * r_val / (p_val + r_val) if (p_val + r_val) > 0 else 0.0
            acc_val = matching_chars / max(n_ref, n_pred) if max(n_ref, n_pred) > 0 else 0.0
            
            prec_list.append(p_val)
            rec_list.append(r_val)
            f1_list.append(f1_val)
            acc_list.append(acc_val)
            
        return {
            "cer": float(cer),
            "wer": float(wer),
            "accuracy": float(np.mean(acc_list)),
            "precision": float(np.mean(prec_list)),
            "recall": float(np.mean(rec_list)),
            "f1": float(np.mean(f1_list))
        }

    # 4. Set up TrainingArguments
    training_args = Seq2SeqTrainingArguments(
        predict_with_generate=True,
        evaluation_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        weight_decay=0.01,
        num_train_epochs=args.epochs,
        logging_strategy="steps",
        logging_steps=10,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        output_dir=str(OUTPUT_DIR),
        logging_dir=str(LOGS_DIR),
        fp16=torch.cuda.is_available(),
        report_to="none"
    )
    
    # 5. Define Seq2SeqTrainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=processor.feature_extractor,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics
    )
    
    # 6. Execute training
    print("Beginning model training...")
    trainer.train()
    
    # 7. Save model and processor
    print("Training finished! Saving fine-tuned checkpoint...")
    trainer.save_model(str(OUTPUT_DIR))
    processor.save_pretrained(str(OUTPUT_DIR))
    print(f"Fine-tuned model checkpoint saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
