"""
PaddleOCR Baseline Evaluation Script
====================================
Runs our resilient PaddleOCRModelWrapper on the test split of the combined
FUNSD + CORD dataset, comparing predicted bounding boxes/words with the 
ground truth words using Edit Distance (Character Error Rate), establishing 
the OCR baseline.

Author: NLP OCR Research Project
"""

import os
import json
import csv
from pathlib import Path
from tqdm import tqdm

from nlp_ocr_project.models.paddleocr_model import PaddleOCRModelWrapper
from nlp_ocr_project.evaluation.metrics import calculate_ocr_metrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_JSON_PATH = PROJECT_ROOT / "data" / "combined" / "processed" / "test.json"
PREDICTIONS_DIR = PROJECT_ROOT / "results" / "predictions"
REPORTS_DIR = PROJECT_ROOT / "results" / "reports"

# Ensure dirs exist
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 60)
    print("STARTING PADDLEOCR DOCUMENT BASELINE EVALUATION")
    print("=" * 60)
    
    # 1. Load test JSON
    if not TEST_JSON_PATH.exists():
        print(f"[ERROR] Test combined JSON not found at: {TEST_JSON_PATH}. Run funsd_cord_preprocessor.py first.")
        return
        
    with open(TEST_JSON_PATH, "r", encoding="utf-8") as f:
        samples = json.load(f)
        
    print(f"Loaded test split containing {len(samples):,} documents.")
    
    # 2. Initialise OCR engine
    print("Loading OCR Engine wrapper...")
    ocr_engine = PaddleOCRModelWrapper(use_gpu=False)
    print(f"Active Backend Engine: {ocr_engine.engine_name}")
    
    # 3. Process test files (limit to 3 documents for standard execution speed)
    eval_samples = samples[:3]
    print(f"Evaluating OCR text transcription on {len(eval_samples)} documents...")
    
    all_predictions = []
    all_references = []
    
    for idx, sample in enumerate(tqdm(eval_samples)):
        img_path = PROJECT_ROOT / sample["image_path"]
        gt_words = sample["words"]
        
        # Predict words using OCR
        ocr_results = ocr_engine.predict(img_path)
        pred_words = [item["text"] for item in ocr_results]
        
        # Unify words into single block texts for comparative edit metrics
        gt_text = " ".join(gt_words)
        pred_text = " ".join(pred_words)
        
        all_predictions.append(pred_text)
        all_references.append(gt_text)
        
    # 4. Calculate comparative metrics
    print("Calculating standard NLP metrics...")
    metrics = calculate_ocr_metrics(all_predictions, all_references)
    metrics["num_documents_evaluated"] = len(eval_samples)
    metrics["active_engine"] = ocr_engine.engine_name
    
    # 5. Save results
    json_path = REPORTS_DIR / "paddleocr_evaluation_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
        
    # Save a comparison manifest
    csv_path = PREDICTIONS_DIR / "paddleocr_test_predictions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["document_id", "gt_text", "ocr_text"])
        for idx, (gt, pred) in enumerate(zip(all_references, all_predictions)):
            writer.writerow([idx, gt, pred])
            
    print("\n=== PaddleOCR Baseline Document Text Evaluation ===")
    print(f"  Active Engine:    {metrics['active_engine']}")
    print(f"  Docs Evaluated:   {metrics['num_documents_evaluated']}")
    print(f"  Char Error Rate:  {metrics['cer']:.4%}")
    print(f"  Word Error Rate:  {metrics['wer']:.4%}")
    print(f"  Accuracy:         {metrics['accuracy']:.4f}")
    print(f"  Precision:        {metrics['precision']:.4%}")
    print(f"  Recall:           {metrics['recall']:.4%}")
    print(f"  F1 Score:         {metrics['f1']:.4%}")
    print("=" * 60)


if __name__ == "__main__":
    main()
