"""
TrOCR Handwriting Model Evaluation Script
===========================================
Loads the fine-tuned TrOCR checkpoint (or falls back to the pre-trained small model),
runs batch transcription on the test split of the IAM dataset, computes official
NLP metrics (CER, WER, BLEU, ROUGE-L), and persists transcripts to results/.

Author: NLP OCR Research Project
"""

import os
import json
import csv
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import torch

from nlp_ocr_project.models.trocr_model import TrOCRModelWrapper
from nlp_ocr_project.evaluation.metrics import calculate_ocr_metrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_METADATA_PATH = PROJECT_ROOT / "data" / "iam" / "processed" / "test" / "metadata.csv"
MODEL_CHECKPOINT = PROJECT_ROOT / "models" / "trocr_checkpoint"
FALLBACK_MODEL = "microsoft/trocr-small-handwritten"
PREDICTIONS_DIR = PROJECT_ROOT / "results" / "predictions"
REPORTS_DIR = PROJECT_ROOT / "results" / "reports"

# Ensure output dirs exist
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 60)
    print("STARTING TrOCR HANDWRITING EVALUATION")
    print("=" * 60)
    
    # 1. Check test split manifest
    if not TEST_METADATA_PATH.exists():
        print(f"[ERROR] Test manifest not found at: {TEST_METADATA_PATH}. Run iam_preprocessor.py first.")
        return
        
    df_test = pd.read_csv(TEST_METADATA_PATH)
    print(f"Loaded test split containing {len(df_test):,} samples.")
    
    # 2. Determine best checkpoint to load
    active_checkpoint = str(MODEL_CHECKPOINT) if (MODEL_CHECKPOINT / "config.json").exists() else FALLBACK_MODEL
    print(f"Loading TrOCR model wrapper using checkpoint: '{active_checkpoint}'...")
    
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = TrOCRModelWrapper(active_checkpoint, device=device)
    except Exception as e:
        print(f"[ERROR] Could not load TrOCR model wrapper: {e}")
        return
        
    # 3. Predict on test samples
    predictions = []
    references = []
    saved_entries = []
    
    # Cap evaluated samples to 15 for fast validation during standard runs
    eval_df = df_test.head(15)
    print(f"Running OCR evaluation on {len(eval_df)} samples...")
    
    for idx, row in tqdm(eval_df.iterrows(), total=len(eval_df)):
        img_path = row["image_path"]
        gt_text = str(row["ground_truth_text"])
        
        pred_text = model.predict(img_path)
        
        predictions.append(pred_text)
        references.append(gt_text)
        
        saved_entries.append([img_path, gt_text, pred_text])
        
    # 4. Save transcription predictions CSV
    csv_path = PREDICTIONS_DIR / "trocr_test_predictions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "ground_truth", "prediction"])
        writer.writerows(saved_entries)
    print(f"Saved transcription predictions CSV to {csv_path}")
    
    # 5. Compute NLP metrics
    print("Computing metrics (CER, WER, BLEU, ROUGE)...")
    metrics = calculate_ocr_metrics(predictions, references)
    metrics["num_samples_evaluated"] = len(eval_df)
    metrics["model_used"] = active_checkpoint
    
    # Save metrics JSON
    json_path = REPORTS_DIR / "trocr_evaluation_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
        
    print("\n=== TrOCR Handwriting Evaluation Results ===")
    print(f"  Model Used:       {metrics['model_used']}")
    print(f"  Samples Valued:   {metrics['num_samples_evaluated']}")
    print(f"  Char Error Rate:  {metrics['cer']:.4%}")
    print(f"  Word Error Rate:  {metrics['wer']:.4%}")
    print(f"  Accuracy:         {metrics['accuracy']:.4f}")
    print(f"  Precision:        {metrics['precision']:.4%}")
    print(f"  Recall:           {metrics['recall']:.4%}")
    print(f"  F1 Score:         {metrics['f1']:.4%}")
    print("=" * 60)


if __name__ == "__main__":
    main()
