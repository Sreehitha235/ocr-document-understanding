"""
Dataset Statistics and Distribution Visualisation Tool
======================================================
Analyses both processed IAM and the combined FUNSD+CORD datasets, 
computes descriptive statistics, and generates publication-grade 
visualisation plots (distributions, proportions, lengths).

Saves outputs to results/plots/ and results/reports/.

Author: NLP OCR Research Project
"""

import os
import json
import csv
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Set publication style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "figure.titlesize": 18
})

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IAM_DIR = PROJECT_ROOT / "data" / "iam" / "processed"
COMBINED_DIR = PROJECT_ROOT / "data" / "combined" / "processed"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
REPORTS_DIR = PROJECT_ROOT / "results" / "reports"

# Ensure dirs exist
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def analyze_iam():
    """Analyze the processed IAM dataset."""
    print("Analysing IAM Handwriting Dataset stats...")
    manifest_path = IAM_DIR / "full_manifest.csv"
    if not manifest_path.exists():
        print("  [WARN] IAM manifest not found. Run iam_preprocessor.py first.")
        return None
        
    df = pd.read_csv(manifest_path)
    
    # Calculate word lengths and character lengths
    df["char_len"] = df["ground_truth_text"].apply(lambda x: len(str(x)))
    df["word_len"] = df["ground_truth_text"].apply(lambda x: len(str(x).split()))
    
    stats = {
        "dataset": "IAM Handwriting",
        "total_samples": len(df),
        "train_samples": len(df[df["split"] == "train"]),
        "val_samples": len(df[df["split"] == "val"]),
        "test_samples": len(df[df["split"] == "test"]),
        "avg_char_length": float(df["char_len"].mean()),
        "max_char_length": int(df["char_len"].max()),
        "avg_word_length": float(df["word_len"].mean()),
        "max_word_length": int(df["word_len"].max()),
    }
    
    # Generate Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    sns.histplot(df, x="char_len", hue="split", multiple="stack", kde=True, ax=axes[0])
    axes[0].set_title("IAM Character Length Distribution")
    axes[0].set_xlabel("Number of Characters")
    axes[0].set_ylabel("Count")
    
    sns.histplot(df, x="word_len", hue="split", multiple="stack", kde=True, ax=axes[1])
    axes[1].set_title("IAM Word Count Distribution")
    axes[1].set_xlabel("Number of Words")
    axes[1].set_ylabel("Count")
    
    plt.tight_layout()
    plot_path = PLOTS_DIR / "iam_distributions.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"  Saved IAM stats plot to {plot_path}")
    
    return stats


def analyze_combined():
    """Analyze the combined FUNSD + CORD dataset."""
    print("Analysing Combined FUNSD + CORD Dataset stats...")
    
    combined_samples = []
    for split in ["train", "val", "test"]:
        split_path = COMBINED_DIR / f"{split}.json"
        if split_path.exists():
            with open(split_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data:
                    item["split"] = split
                    combined_samples.append(item)
                    
    if not combined_samples:
        print("  [WARN] Processed combined splits not found. Run funsd_cord_preprocessor.py first.")
        return None
        
    df = pd.DataFrame(combined_samples)
    df["num_words"] = df["words"].apply(len)
    
    # Collect labels
    all_labels = []
    for item in combined_samples:
        all_labels.extend(item["labels"])
        
    label_series = pd.Series(all_labels)
    # Simplify label categories (strip I- and B-)
    simplified_labels = label_series.apply(lambda x: x.split("-")[-1] if "-" in x else x)
    label_counts = simplified_labels.value_counts()
    
    stats = {
        "dataset": "FUNSD + CORD Combined",
        "total_samples": len(df),
        "train_samples": len(df[df["split"] == "train"]),
        "val_samples": len(df[df["split"] == "val"]),
        "test_samples": len(df[df["split"] == "test"]),
        "source_funsd": len(df[df["source"] == "FUNSD"]),
        "source_cord": len(df[df["source"] == "CORD"]),
        "avg_words_per_doc": float(df["num_words"].mean()),
        "max_words_per_doc": int(df["num_words"].max()),
        "label_distributions": label_counts.to_dict()
    }
    
    # Generate Plot
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # 1. Source distribution
    df["source"].value_counts().plot.pie(autopct="%1.1f%%", ax=axes[0], colors=["#5D9CEC", "#FC6E51"])
    axes[0].set_title("Dataset Composition (FUNSD vs CORD)")
    axes[0].set_ylabel("")
    
    # 2. Word counts
    sns.boxplot(data=df, x="source", y="num_words", hue="split", ax=axes[1])
    axes[1].set_title("Words per Document by Dataset")
    axes[1].set_xlabel("Dataset Source")
    axes[1].set_ylabel("Word Count")
    
    # 3. Label distribution
    label_counts.plot.bar(ax=axes[2], color="#48CFAD")
    axes[2].set_title("Unified Entity Label Distribution")
    axes[2].set_xlabel("Entity Label")
    axes[2].set_ylabel("Frequency")
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plot_path = PLOTS_DIR / "combined_distributions.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"  Saved Combined stats plot to {plot_path}")
    
    return stats


def main():
    print("=" * 60)
    print("COMPREHENSIVE DATASET ANALYSIS")
    print("=" * 60)
    
    iam_stats = analyze_iam()
    combined_stats = analyze_combined()
    
    # Save a text report
    report_path = REPORTS_DIR / "dataset_statistics.json"
    report_data = {
        "iam_handwriting": iam_stats,
        "combined_document_understanding": combined_stats
    }
    
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=4)
        
    print(f"\nSaved statistics JSON report to {report_path}")
    
    # Console presentation
    if iam_stats:
        print("\n--- IAM Handwriting Statistics ---")
        print(f"  Total Samples     : {iam_stats['total_samples']:,}")
        print(f"  Train/Val/Test    : {iam_stats['train_samples']} / {iam_stats['val_samples']} / {iam_stats['test_samples']}")
        print(f"  Avg Character Len : {iam_stats['avg_char_length']:.2f}")
        print(f"  Avg Word Count    : {iam_stats['avg_word_length']:.2f}")
        
    if combined_stats:
        print("\n--- Combined FUNSD + CORD Statistics ---")
        print(f"  Total Documents   : {combined_stats['total_samples']:,}")
        print(f"  FUNSD Samples     : {combined_stats['source_funsd']:,}")
        print(f"  CORD Samples      : {combined_stats['source_cord']:,}")
        print(f"  Avg Words/Doc     : {combined_stats['avg_words_per_doc']:.2f}")
        print(f"  Labels Breakdown  :")
        for label, count in combined_stats["label_distributions"].items():
            print(f"    {label:<10}: {count:,}")
            
    print("\n" + "=" * 60)
    print("DATASET ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
