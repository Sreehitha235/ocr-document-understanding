"""
Kaggle Notebook: Fine-Tune LayoutLMv3 on FUNSD + CORD Datasets
================================================================
Runtime: GPU T4 | ~20-30 minutes
After training, download the 'layoutlmv3_checkpoint' folder and place it in:
  nlp_ocr_project/models/layoutlmv3_checkpoint/
"""

# Step 1: Install dependencies
!pip install -q transformers datasets evaluate seqeval pillow

import os
import json
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from datasets import load_dataset, Features, Sequence, Value, ClassLabel, Array2D
from transformers import (
    AutoProcessor,
    LayoutLMv3ForTokenClassification,
    TrainingArguments,
    Trainer,
    default_data_collator
)
import evaluate

print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")

# Step 2: Load FUNSD dataset
print("Loading FUNSD dataset...")
funsd = load_dataset("nielsr/funsd-layoutlmv3", trust_remote_code=True)

# Define label mapping
LABEL_LIST = ["O", "B-HEADER", "I-HEADER", "B-QUESTION", "I-QUESTION", "B-ANSWER", "I-ANSWER"]
id2label = {i: l for i, l in enumerate(LABEL_LIST)}
label2id = {l: i for i, l in enumerate(LABEL_LIST)}
NUM_LABELS = len(LABEL_LIST)

# Step 3: Load processor and model
MODEL_NAME = "microsoft/layoutlmv3-base"
processor = AutoProcessor.from_pretrained(MODEL_NAME, apply_ocr=False)
model = LayoutLMv3ForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=id2label,
    label2id=label2id,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Step 4: Preprocessing
def preprocess_funsd(examples):
    images = [img.convert("RGB") for img in examples["image"]]
    words = examples["tokens"]
    boxes = examples["bboxes"]
    word_labels = examples["ner_tags"]
    
    encoding = processor(
        images,
        words,
        boxes=boxes,
        word_labels=word_labels,
        truncation=True,
        padding="max_length",
        max_length=512,
        return_tensors="pt"
    )
    return encoding

print("Preprocessing FUNSD dataset...")
train_ds = funsd["train"]
test_ds = funsd["test"]

# Process in batches
train_ds = train_ds.map(
    preprocess_funsd,
    batched=True,
    batch_size=8,
    remove_columns=train_ds.column_names,
)
test_ds = test_ds.map(
    preprocess_funsd,
    batched=True,
    batch_size=8,
    remove_columns=test_ds.column_names,
)

train_ds.set_format("torch")
test_ds.set_format("torch")

print(f"Train: {len(train_ds)} | Test: {len(test_ds)}")

# Step 5: Metrics
seqeval_metric = evaluate.load("seqeval")

def compute_metrics(pred):
    predictions, labels = pred
    predictions = np.argmax(predictions, axis=2)
    
    true_predictions = []
    true_labels = []
    
    for prediction, label in zip(predictions, labels):
        true_pred = []
        true_lab = []
        for p, l in zip(prediction, label):
            if l != -100:
                true_pred.append(id2label[p])
                true_lab.append(id2label[l])
        true_predictions.append(true_pred)
        true_labels.append(true_lab)
    
    results = seqeval_metric.compute(predictions=true_predictions, references=true_labels)
    
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }

# Step 6: Training
OUTPUT_DIR = "/kaggle/working/layoutlmv3_checkpoint"

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=10,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=5e-5,
    weight_decay=0.01,
    warmup_ratio=0.1,
    logging_steps=25,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    fp16=torch.cuda.is_available(),
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    seed=42,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    compute_metrics=compute_metrics,
    data_collator=default_data_collator,
)

print("=" * 60)
print("STARTING LayoutLMv3 FINE-TUNING ON FUNSD DATASET")
print("=" * 60)
trainer.train()

# Step 7: Evaluate on test set
print("\n" + "=" * 60)
print("EVALUATING ON TEST SET")
print("=" * 60)
test_results = trainer.evaluate(test_ds)
print(f"Test Precision: {test_results['eval_precision']:.4f}")
print(f"Test Recall:    {test_results['eval_recall']:.4f}")
print(f"Test F1:        {test_results['eval_f1']:.4f}")
print(f"Test Accuracy:  {test_results['eval_accuracy']:.4f}")
print(f"Test Loss:      {test_results['eval_loss']:.4f}")

print("\n" + "=" * 60)
print("FINAL TEST SET RESULTS")
print("=" * 60)
print(f"  Precision: {test_results['eval_precision']:.4f}")
print(f"  Recall:    {test_results['eval_recall']:.4f}")
print(f"  F1 Score:  {test_results['eval_f1']:.4f}")
print(f"  Accuracy:  {test_results['eval_accuracy']:.4f}")
print(f"  Loss:      {test_results['eval_loss']:.4f}")
print("=" * 60)

# Step 8: Save final checkpoint
print("\nSaving final model checkpoint...")
trainer.save_model(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)

# Save metrics
metrics = {
    "precision": float(test_results['eval_precision']),
    "recall": float(test_results['eval_recall']),
    "f1": float(test_results['eval_f1']),
    "accuracy": float(test_results['eval_accuracy']),
    "loss": float(test_results['eval_loss']),
}
with open(os.path.join(OUTPUT_DIR, "eval_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=4)

print(f"\n✅ Checkpoint saved to: {OUTPUT_DIR}")
print("Download this folder and place it at: nlp_ocr_project/models/layoutlmv3_checkpoint/")
print("\nDONE! You can now download the checkpoint from the Output tab.")
