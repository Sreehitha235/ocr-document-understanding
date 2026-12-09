"""
Kaggle Notebook: Fine-Tune TrOCR on IAM Handwriting Dataset
=============================================================
Runtime: GPU T4 | ~30-45 minutes
After training, download the 'trocr_checkpoint' folder and place it in:
  nlp_ocr_project/models/trocr_checkpoint/
"""

# Step 1: Install dependencies
pip install -q transformers datasets jiwer evaluate pillow sentencepiece

import os
import torch
import evaluate
import numpy as np
from pathlib import Path
from PIL import Image
from datasets import load_dataset
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)

print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")

# Step 2: Load IAM dataset from HuggingFace
print("Loading IAM Handwriting dataset...")
dataset = load_dataset("Teklia/IAM-line", split="train", trust_remote_code=True)

# Split into train/val/test (80/10/10)
split1 = dataset.train_test_split(test_size=0.2, seed=42)
train_ds = split1["train"]
split2 = split1["test"].train_test_split(test_size=0.5, seed=42)
val_ds = split2["train"]
test_ds = split2["test"]

print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

# Step 3: Load TrOCR processor and model
MODEL_NAME = "microsoft/trocr-small-handwritten"
processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)

# Configure decoder
model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.bos_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.eos_token_id = processor.tokenizer.sep_token_id
model.config.vocab_size = model.config.decoder.vocab_size

# Set directly on the decoder module config as well
model.config.decoder.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.decoder.bos_token_id = processor.tokenizer.cls_token_id
model.config.decoder.pad_token_id = processor.tokenizer.pad_token_id
model.config.decoder.eos_token_id = processor.tokenizer.sep_token_id

# Configure generation parameters on model.generation_config (Hugging Face standard)
model.generation_config.max_length = 64
model.generation_config.num_beams = 4
model.generation_config.pad_token_id = processor.tokenizer.pad_token_id
model.generation_config.eos_token_id = processor.tokenizer.sep_token_id
model.generation_config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.generation_config.bos_token_id = processor.tokenizer.cls_token_id

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Step 4: Preprocessing
def preprocess(examples):
    images = [img.convert("RGB") for img in examples["image"]]
    pixel_values = processor(images=images, return_tensors="pt").pixel_values
    labels = processor.tokenizer(
        examples["text"],
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt"
    ).input_ids
    # Replace padding token id with -100 so it's ignored in loss
    labels[labels == processor.tokenizer.pad_token_id] = -100
    return {"pixel_values": pixel_values, "labels": labels}

print("Preprocessing datasets...")
train_ds = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
val_ds = val_ds.map(preprocess, batched=True, remove_columns=val_ds.column_names)
test_ds = test_ds.map(preprocess, batched=True, remove_columns=test_ds.column_names)

train_ds.set_format("torch")
val_ds.set_format("torch")
test_ds.set_format("torch")

# Step 5: Metrics
cer_metric = evaluate.load("cer")
wer_metric = evaluate.load("wer")

def compute_metrics(pred):
    labels_ids = pred.label_ids
    pred_ids = pred.predictions

    # Replace -100 with pad token
    labels_ids[labels_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.batch_decode(labels_ids, skip_special_tokens=True)

    cer = cer_metric.compute(predictions=pred_str, references=label_str)
    wer = wer_metric.compute(predictions=pred_str, references=label_str)

    return {"cer": cer, "wer": wer}

# Step 6: Training
OUTPUT_DIR = "/kaggle/working/trocr_checkpoint"

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=2,              # Reduced epochs for ultra-fast training (~10 mins)
    per_device_train_batch_size=32,   # Increased batch size to maximize GPU usage
    per_device_eval_batch_size=32,
    learning_rate=5e-5,
    weight_decay=0.01,
    warmup_steps=100,
    logging_steps=50,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=1,
    predict_with_generate=True,
    fp16=torch.cuda.is_available(),
    load_best_model_at_end=True,
    metric_for_best_model="cer",
    greater_is_better=False,
    seed=42,
    report_to="none",
    remove_unused_columns=False,
)

# Use DataCollatorForSeq2Seq which is the correct collator for Seq2SeqTrainer!
data_collator = DataCollatorForSeq2Seq(tokenizer=processor.tokenizer, model=model)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics,
    data_collator=data_collator,
    tokenizer=processor.tokenizer,
)

print("=" * 60)
print("STARTING TrOCR FINE-TUNING ON IAM DATASET")
print("=" * 60)
trainer.train()

# Step 7: Evaluate on test set
print("\n" + "=" * 60)
print("EVALUATING ON TEST SET")
print("=" * 60)
test_results = trainer.evaluate(test_ds)
print(f"Test CER: {test_results['eval_cer']:.4f}")
print(f"Test WER: {test_results['eval_wer']:.4f}")
print(f"Test Loss: {test_results['eval_loss']:.4f}")

# Step 8: Compute full metrics on test set
print("\nGenerating detailed predictions on test set...")
predictions = trainer.predict(test_ds)
pred_ids = predictions.predictions
label_ids = predictions.label_ids
label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
label_str = processor.batch_decode(label_ids, skip_special_tokens=True)

# Character-level precision, recall, F1
from collections import Counter

total_tp, total_fp, total_fn = 0, 0, 0
correct_sequences = 0

for pred, ref in zip(pred_str, label_str):
    pred_chars = Counter(pred)
    ref_chars = Counter(ref)
    
    tp = sum((pred_chars & ref_chars).values())
    fp = sum((pred_chars - ref_chars).values())
    fn = sum((ref_chars - pred_chars).values())
    
    total_tp += tp
    total_fp += fp
    total_fn += fn
    
    if pred.strip() == ref.strip():
        correct_sequences += 1

precision = total_tp / (total_tp + total_fp + 1e-8)
recall = total_tp / (total_tp + total_fn + 1e-8)
f1 = 2 * precision * recall / (precision + recall + 1e-8)
accuracy = correct_sequences / len(pred_str)

print("\n" + "=" * 60)
print("FINAL TEST SET RESULTS")
print("=" * 60)
print(f"  CER:       {test_results['eval_cer']:.4f}")
print(f"  WER:       {test_results['eval_wer']:.4f}")
print(f"  Accuracy:  {accuracy:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1 Score:  {f1:.4f}")
print(f"  Loss:      {test_results['eval_loss']:.4f}")
print("=" * 60)

# Step 9: Save final checkpoint
print("\nSaving final model checkpoint...")
trainer.save_model(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)

# Save metrics to JSON
import json
metrics = {
    "cer": float(test_results['eval_cer']),
    "wer": float(test_results['eval_wer']),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1": float(f1),
    "loss": float(test_results['eval_loss']),
}
with open(os.path.join(OUTPUT_DIR, "eval_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=4)

print(f"\n✅ Checkpoint saved to: {OUTPUT_DIR}")
print("Download this folder and place it at: nlp_ocr_project/models/trocr_checkpoint/")

# Automatically zip output for easy download
import shutil
shutil.make_archive('/kaggle/working/trocr_checkpoint', 'zip', OUTPUT_DIR)
print("\n✅ Automatically zipped output into: /kaggle/working/trocr_checkpoint.zip")
print("\nDONE! You can now download the checkpoint zip file from the Output tab.")
