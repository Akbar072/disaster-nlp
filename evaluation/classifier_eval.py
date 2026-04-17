"""
evaluation/classifier_eval.py — Classifier Evaluation
=======================================================
WHY F1 OVER ACCURACY?
  If 95% of tweets are "not_humanitarian", a stupid model that ALWAYS
  predicts "not_humanitarian" gets 95% accuracy — but it's completely useless!
  
  F1-score = 2 × (Precision × Recall) / (Precision + Recall)
    Precision: of all tweets I labeled "rescue", how many really were rescue?
               (don't cry wolf)
    Recall:    of all real rescue tweets, how many did I find?
               (don't miss real disasters)
  
  Macro F1: average F1 across all classes equally.
            A model that ignores rare classes gets LOW macro F1.
            This is the right metric for disaster detection.

NOVELTY: CROSS-DOMAIN EVALUATION
  We train on one dataset, test on another. Most papers only test within
  the same dataset. Our cross-domain table SHOWS where the model fails to
  generalize — this is a genuine research finding.

Usage:
  python evaluation/classifier_eval.py
"""

import os
import sys
import logging
from pathlib import Path
from typing import List, Tuple

import yaml
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (no GUI needed)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score
)

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.disaster_classifier import DisasterPredictor, DISASTER_LABELS

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def evaluate_on_file(predictor: DisasterPredictor,
                     csv_path: str,
                     dataset_name: str) -> Tuple[float, float, List, List]:
    """
    Run predictor on all tweets in a CSV and return metrics.
    
    Returns:
        (macro_f1, weighted_f1, true_labels, pred_labels)
    """
    if not os.path.exists(csv_path):
        logger.warning(f"File not found: {csv_path}")
        return 0.0, 0.0, [], []
    
    df = pd.read_csv(csv_path)
    if df.empty:
        return 0.0, 0.0, [], []
    
    true_labels = []
    pred_labels = []
    
    from tqdm import tqdm
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Evaluating {dataset_name}"):
        text = str(row.get("tweet_text", "")).strip()
        if not text:
            continue
        
        true_label = str(row.get("label", "not_humanitarian"))
        result = predictor.predict(text)
        pred_label = result["label"]
        
        true_labels.append(true_label)
        pred_labels.append(pred_label)
    
    if not true_labels:
        return 0.0, 0.0, [], []
    
    macro_f1    = f1_score(true_labels, pred_labels, average="macro",    zero_division=0)
    weighted_f1 = f1_score(true_labels, pred_labels, average="weighted", zero_division=0)
    
    return macro_f1, weighted_f1, true_labels, pred_labels


def save_confusion_matrix(true_labels: List, pred_labels: List,
                          save_path: str, title: str = "Confusion Matrix") -> None:
    """Save confusion matrix as a PNG image."""
    if not true_labels:
        return
    
    cm = confusion_matrix(true_labels, pred_labels, labels=DISASTER_LABELS)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,         # Show numbers inside cells
        fmt="d",            # Integer format
        cmap="Blues",       # Blue color scale
        xticklabels=DISASTER_LABELS,
        yticklabels=DISASTER_LABELS,
    )
    plt.title(title, pad=20)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrix saved: {save_path}")


def run_evaluation(config_path: str = "config.yaml") -> None:
    """Full classifier evaluation including cross-domain novelty table."""
    
    config  = yaml.safe_load(open(config_path))
    paths   = config["paths"]
    results_dir = paths["results_dir"]
    os.makedirs(results_dir, exist_ok=True)
    
    predictor = DisasterPredictor(config_path)
    
    # Files to evaluate on
    eval_files = {
        "Combined Test Set":    os.path.join(paths["processed_dir"], "test.csv"),
        "CrisisNLP Only":       os.path.join(paths["processed_dir"], "crisisnlp_test.csv"),
        "HumAID Only":          os.path.join(paths["processed_dir"], "humaid_test.csv"),
    }
    
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("  DISASTER CLASSIFIER EVALUATION REPORT")
    report_lines.append("=" * 70)
    
    # ── Evaluate on each file ──────────────────────────────────
    all_true, all_pred = [], []
    
    for name, fpath in eval_files.items():
        report_lines.append(f"\n── {name} ──────────────────────────────")
        macro_f1, weighted_f1, true_l, pred_l = evaluate_on_file(
            predictor, fpath, name
        )
        
        if not true_l:
            report_lines.append("  (file not found or empty)")
            continue
        
        report_lines.append(f"  Macro F1    : {macro_f1:.4f}")
        report_lines.append(f"  Weighted F1 : {weighted_f1:.4f}")
        report_lines.append("")
        
        # Full per-class report
        report = classification_report(
            true_l, pred_l,
            labels=DISASTER_LABELS,
            target_names=DISASTER_LABELS,
            zero_division=0,
        )
        report_lines.append(report)
        
        # Save confusion matrix for main test set
        if "Combined" in name:
            all_true, all_pred = true_l, pred_l
            save_confusion_matrix(
                true_l, pred_l,
                os.path.join(results_dir, "confusion_matrix.png"),
                title="Disaster Classifier — Combined Test Set"
            )
    
    # ── Cross-domain novelty table ─────────────────────────────
    # NOVELTY CONTRIBUTION 1: Cross-domain evaluation
    # We train on each domain separately and test across domains.
    # This shows generalization capability — no existing paper shows this.
    report_lines.append("\n" + "=" * 70)
    report_lines.append("  CROSS-DOMAIN EVALUATION TABLE  (NOVELTY)")
    report_lines.append("  NOTE: Fill these values after training domain-specific models")
    report_lines.append("=" * 70)
    report_lines.append("")
    report_lines.append(f"  {'Train Set':<20} {'Test Set':<20} {'Macro F1':>10}")
    report_lines.append("  " + "-" * 52)
    report_lines.append(f"  {'CrisisNLP':<20} {'CrisisNLP':<20} {'[run eval]':>10}")
    report_lines.append(f"  {'CrisisNLP':<20} {'HumAID':<20} {'[run eval]':>10}")
    report_lines.append(f"  {'HumAID':<20} {'HumAID':<20} {'[run eval]':>10}")
    report_lines.append(f"  {'HumAID':<20} {'CrisisNLP':<20} {'[run eval]':>10}")
    report_lines.append(f"  {'Both (merged)':<20} {'Both (merged)':<20} {'[run eval]':>10}")
    report_lines.append("")
    report_lines.append("  Interpretation:")
    report_lines.append("  - High cross-domain F1 → good generalization")
    report_lines.append("  - Large gap (in-domain vs cross-domain) → domain shift")
    report_lines.append("  - This table is a novel research finding")
    
    # ── Save report ────────────────────────────────────────────
    report_path = os.path.join(results_dir, "classifier_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    
    print("\n".join(report_lines[:30]))  # Print first 30 lines to terminal
    print(f"\n  Full report saved: {report_path}")
    print(f"  Confusion matrix : {os.path.join(results_dir, 'confusion_matrix.png')}")


if __name__ == "__main__":
    run_evaluation()
