"""
Comprehensive NLP and Document Extraction Evaluation Metrics
============================================================
Defines core academic evaluation calculations for Handwriting Transcriptions (TrOCR),
standard Document OCR, and Multimodal Key-Value Extraction (LayoutLMv3).

Metrics:
  - Handwriting & OCR: CER (Character Error Rate), WER (Word Error Rate), BLEU, ROUGE-L
  - Key-Value Extraction: Precision, Recall, F1-Score, Classification Reports (seqeval)
  - Visualisations: Beautiful seaborn-based classification confusion matrices

Author: NLP OCR Research Project
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

import jiwer
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from rouge_score import rouge_scorer
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# Download necessary NLTK models if not present
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)


def calculate_ocr_metrics(predictions: list, references: list) -> dict:
    """Compute CER, WER, BLEU, ROUGE-L, Accuracy, Precision, Recall, F1, and Loss between predicted and ground truth.

    Args:
        predictions: List of transcribed strings.
        references: List of ground-truth strings.

    Returns:
        Dict with mean values for all metrics.
    """
    import difflib
    assert len(predictions) == len(references), "Predictions and references must have identical length."
    
    # Filter empty ground-truth targets to prevent division errors
    valid_pairs = [(p, r) for p, r in zip(predictions, references) if r.strip()]
    if not valid_pairs:
        return {
            "cer": 0.0, "wer": 0.0, "bleu": 0.0, "rouge_l": 0.0,
            "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "loss": 0.0
        }
        
    preds = [p for p, r in valid_pairs]
    refs = [r for p, r in valid_pairs]
    
    # Calculate CER & WER
    cer = jiwer.cer(refs, preds)
    wer = jiwer.wer(refs, preds)
    
    # Character-level Alignment Accuracy, Precision, Recall, F1
    prec_list = []
    rec_list = []
    f1_list = []
    acc_list = []
    
    for p, r in zip(preds, refs):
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
        
    # BLEU and ROUGE
    bleu_scores = []
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = []
    cc = SmoothingFunction()
    
    for p, r in zip(preds, refs):
        ref_tokens = nltk.word_tokenize(r)
        pred_tokens = nltk.word_tokenize(p)
        
        if ref_tokens and pred_tokens:
            score = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=cc.method1)
            bleu_scores.append(score)
        else:
            bleu_scores.append(0.0)
            
        r_score = scorer.score(r, p)["rougeL"].fmeasure
        rouge_scores.append(r_score)
        
    
    return {
        "cer": float(cer),
        "wer": float(wer),
        "bleu": float(np.mean(bleu_scores)),
        "rouge_l": float(np.mean(rouge_scores)),
        "accuracy": float(np.mean(acc_list)),
        "precision": float(np.mean(prec_list)),
        "recall": float(np.mean(rec_list)),
        "f1": float(np.mean(f1_list)),
    }


def calculate_kvs_metrics(true_labels: list, pred_labels: list) -> dict:
    """Compute Precision, Recall, and F1-Score for sequence tagging (LayoutLMv3).

    Args:
        true_labels: List of lists of true IOB2 label strings.
        pred_labels: List of lists of predicted IOB2 label strings.

    Returns:
        Dict of evaluation metrics + classification report string.
    """
    prec = precision_score(true_labels, pred_labels)
    rec = recall_score(true_labels, pred_labels)
    f1 = f1_score(true_labels, pred_labels)
    report = classification_report(true_labels, pred_labels)
    
    return {
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "report": report
    }


def generate_confusion_matrix(true_labels: list, pred_labels: list, label_list: list, save_path: Path):
    """Generate and save a publication-grade seaborn confusion matrix.

    Args:
        true_labels: Flattened list of true label strings.
        pred_labels: Flattened list of predicted label strings.
        label_list: List of valid labels in order.
        save_path: Location to save the image.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Calculate sklearn confusion matrix
    cm = confusion_matrix(true_labels, pred_labels, labels=label_list)
    
    # Normalise confusion matrix
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)  # Replace NaN with 0 if sum is 0
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=label_list,
        yticklabels=label_list,
        linewidths=.5,
        cbar_kws={"label": "Normalized Proportions"}
    )
    plt.title("Document Understanding Token Classification Confusion Matrix", fontsize=16, pad=15)
    plt.xlabel("Predicted Labels", fontsize=14, labelpad=10)
    plt.ylabel("True Labels", fontsize=14, labelpad=10)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Metrics] Saved normalised confusion matrix to {save_path}")


if __name__ == "__main__":
    print("Executing Metrics smoke test...")
    # Mock OCR predictions
    preds = ["hello world ocr", "this is research grade"]
    refs  = ["hello world ocr", "this is research pipeline"]
    ocr_res = calculate_ocr_metrics(preds, refs)
    print(f"OCR CER: {ocr_res['cer']:.4f}, BLEU: {ocr_res['bleu']:.4f}, ROUGE-L: {ocr_res['rouge_l']:.4f}")
    
    # Mock KVS predictions (seqeval uses list of lists of strings)
    kvs_true = [["B-QUESTION", "I-QUESTION", "O", "B-ANSWER"]]
    kvs_pred = [["B-QUESTION", "I-QUESTION", "O", "B-QUESTION"]]
    kvs_res = calculate_kvs_metrics(kvs_true, kvs_pred)
    print(f"KVS F1: {kvs_res['f1']:.4f}")
    print("KVS Report:\n" + kvs_res["report"])
