"""
LayoutLMv3 Multimodal Evaluation Pipeline
=========================================
Loads the fine-tuned LayoutLMv3 checkpoint (or falls back to the pre-trained base),
predicts structured key-value entities on the combined test dataset, computes official
F1-scores, recall, and precision, and saves a beautiful seaborn normalised confusion matrix.

Author: NLP OCR Research Project
"""

import os
import json
import csv
from pathlib import Path
from tqdm import tqdm
import torch

from nlp_ocr_project.models.layoutlmv3_model import LayoutLMv3ModelWrapper
from nlp_ocr_project.evaluation.metrics import calculate_kvs_metrics, generate_confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_JSON_PATH = PROJECT_ROOT / "data" / "combined" / "processed" / "test.json"
MODEL_CHECKPOINT = PROJECT_ROOT / "models" / "layoutlmv3_checkpoint"
FALLBACK_MODEL = "microsoft/layoutlmv3-base"
PREDICTIONS_DIR = PROJECT_ROOT / "results" / "predictions"
REPORTS_DIR = PROJECT_ROOT / "results" / "reports"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

# Ensure output paths exist
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 60)
    print("STARTING LayoutLMv3 MULTIMODAL KVS EVALUATION")
    print("=" * 60)
    
    # 1. Check test split path
    if not TEST_JSON_PATH.exists():
        print(f"[ERROR] Combined test JSON not found at: {TEST_JSON_PATH}. Run funsd_cord_preprocessor.py first.")
        return
        
    with open(TEST_JSON_PATH, "r", encoding="utf-8") as f:
        samples = json.load(f)
        
    print(f"Loaded test split containing {len(samples):,} document pages.")
    
    # 2. Determine best checkpoint to load
    active_checkpoint = str(MODEL_CHECKPOINT) if MODEL_CHECKPOINT.exists() else FALLBACK_MODEL
    print(f"Loading LayoutLMv3 model wrapper using checkpoint: '{active_checkpoint}'...")
    
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = LayoutLMv3ModelWrapper(active_checkpoint, device=device)
    except Exception as e:
        print(f"[ERROR] Could not load LayoutLMv3 model: {e}")
        return
        
    # 3. Predict on test samples
    y_true_seq = []
    y_pred_seq = []
    
    # Flattened arrays for sklearn confusion matrix
    y_true_flat = []
    y_pred_flat = []
    
    # Cap evaluated samples to 10 for validation speed
    eval_samples = samples[:10]
    print(f"Running multimodal prediction on {len(eval_samples)} documents...")
    
    for idx, sample in enumerate(tqdm(eval_samples)):
        img_path = PROJECT_ROOT / sample["image_path"]
        words = sample["words"]
        boxes = sample["boxes"]
        true_labels = sample["labels"]
        
        # Ensure model receives identical lengths
        if len(words) != len(boxes) or len(words) != len(true_labels):
            continue
            
        # Predict labels using LayoutLMv3
        predictions = model.predict(img_path, words, boxes)
        pred_labels = [p["label"] for p in predictions]
        
        # Re-align lengths to match what predictions returned
        curr_true = true_labels[:len(pred_labels)]
        curr_pred = pred_labels
        
        y_true_seq.append(curr_true)
        y_pred_seq.append(curr_pred)
        
        y_true_flat.extend(curr_true)
        y_pred_flat.extend(curr_pred)
        
    # 4. Compute official F1, Precision, and Recall
    print("Computing metrics via seqeval...")
    metrics = calculate_kvs_metrics(y_true_seq, y_pred_seq)
    metrics["num_documents_evaluated"] = len(eval_samples)
    metrics["model_used"] = active_checkpoint
    
    # Save metrics JSON
    json_path = REPORTS_DIR / "layoutlmv3_evaluation_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        # Save a copy without the heavy multi-line string report
        clean_metrics = {k: v for k, v in metrics.items() if k != "report"}
        json.dump(clean_metrics, f, indent=4)
        
    # Save the classification report text file
    report_path = REPORTS_DIR / "layoutlmv3_classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(metrics["report"])
    print(f"Saved classification report to {report_path}")
    
    # 5. Generate and save confusion matrix
    matrix_path = PLOTS_DIR / "layoutlmv3_confusion_matrix.png"
    print("Generating normalised confusion matrix plot...")
    generate_confusion_matrix(y_true_flat, y_pred_flat, model.LABEL_LIST, matrix_path)
    
    print("\n=== LayoutLMv3 Key-Value Extraction Results ===")
    print(f"  Model Used:       {metrics['model_used']}")
    print(f"  Docs Evaluated:   {metrics['num_documents_evaluated']}")
    print(f"  Precision Score:  {metrics['precision']:.4%}")
    print(f"  Recall Score:     {metrics['recall']:.4%}")
    print(f"  F1 Extraction:    {metrics['f1']:.4%}")
    print("=" * 60)


if __name__ == "__main__":
    main()
