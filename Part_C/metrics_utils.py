"""
Task 5: evaluation, comparison and error analysis.

Threshold selection happens on the VALIDATION set only; the test set is
touched exactly once, with that threshold already fixed. This matches the
assignment's rule: "choose one decision threshold per model on the
validation set ... apply it unchanged to the test set."
"""

from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Threshold selection (validation set only)
# ---------------------------------------------------------------------------

def select_threshold_max_f1(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    """Sweep thresholds and return the one maximising F1 on the validation set."""
    thresholds = np.linspace(0.01, 0.99, 197)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        preds = (val_probs >= t).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return float(best_t)


def select_threshold_recall_at_fpr(
    y_val: np.ndarray, val_probs: np.ndarray, max_fpr: float = 0.01
) -> float:
    """
    Return the threshold giving the highest recall while keeping FPR <= max_fpr
    on the validation set. Falls back to the strictest threshold (1.0, i.e.
    flag nothing) only if no threshold satisfies the constraint.
    """
    thresholds = np.linspace(0.01, 0.99, 197)
    best_t, best_recall = 1.0, -1.0
    for t in thresholds:
        preds = (val_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, preds, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        if fpr <= max_fpr:
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            if recall > best_recall:
                best_recall, best_t = recall, t
    return float(best_t)


# ---------------------------------------------------------------------------
# Core metric computation at a fixed threshold
# ---------------------------------------------------------------------------

def compute_metrics_at_threshold(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> dict:
    """
    Threshold-dependent metrics (F1, precision, recall, FPR) plus
    threshold-independent ranking metrics (PR-AUC, ROC-AUC).
    """
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "threshold": threshold,
        "pr_auc": average_precision_score(y_true, probs),
        "roc_auc": roc_auc_score(y_true, probs),
        "f1": f1_score(y_true, preds, zero_division=0),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "fpr": fpr,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def build_comparison_table(
    model_results: dict, train_time_col: bool = True
) -> pd.DataFrame:
    """
    model_results: {model_name: {metrics_dict with optional train_time_sec,
                                  inference_time_per_10k_sec}}
    Returns a tidy DataFrame, one row per model, matching the Task 5 table:
    PR-AUC, F1, precision, recall, FPR, ROC-AUC, training time, inference time.
    """
    rows = []
    for name, m in model_results.items():
        rows.append(
            {
                "model": name,
                "PR-AUC": m["pr_auc"],
                "F1": m["f1"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "FPR": m["fpr"],
                "ROC-AUC": m["roc_auc"],
                "Train time (s)": m.get("train_time_sec", np.nan),
                "Inference time / 10k flows (s)": m.get("inference_time_per_10k_sec", np.nan),
            }
        )
    return pd.DataFrame(rows).set_index("model")


# ---------------------------------------------------------------------------
# Per-attack-label recall (Task 5, step 3)
# ---------------------------------------------------------------------------

def per_attack_recall(
    y_true_binary: np.ndarray,
    preds_binary: np.ndarray,
    attack_labels: np.ndarray,
    small_sample_threshold: int = 30,
) -> pd.DataFrame:
    """
    Recall per original attack label (e.g. 'DDoS', 'PortScan', 'Heartbleed'),
    restricted to rows where the true label is an attack (y_true_binary == 1).
    BENIGN rows are excluded since recall is only meaningful for the positive
    (attack) class per label.

    Labels with very few test examples (< small_sample_threshold) are flagged
    so you don't draw conclusions from them, per the assignment's instruction
    for Heartbleed / SQL Injection / Infiltration.
    """
    df = pd.DataFrame(
        {
            "y_true": y_true_binary,
            "y_pred": preds_binary,
            "attack_label": attack_labels,
        }
    )
    attack_rows = df[df["y_true"] == 1]

    records = []
    for label, group in attack_rows.groupby("attack_label"):
        total = len(group)
        detected = int((group["y_pred"] == 1).sum())
        recall = detected / total if total > 0 else np.nan
        records.append(
            {
                "attack_label": label,
                "detected": detected,
                "total": total,
                "recall": recall,
                "low_sample_warning": total < small_sample_threshold,
            }
        )
    out = pd.DataFrame(records).sort_values("total", ascending=False).reset_index(drop=True)
    return out


def inspect_misclassified(
    y_true_binary: np.ndarray,
    preds_binary: np.ndarray,
    attack_labels: np.ndarray,
    n_examples: int = 10,
    kind: str = "both",
    random_state: int = 0,
) -> pd.DataFrame:
    """
    Returns a small table of misclassified rows (by index) for manual
    inspection (Task 5, step 4). kind: 'fn' (missed attacks), 'fp' (false
    alarms) or 'both'.
    """
    rng = np.random.RandomState(random_state)
    df = pd.DataFrame(
        {
            "y_true": y_true_binary,
            "y_pred": preds_binary,
            "attack_label": attack_labels,
        }
    )
    df["error_type"] = np.select(
        [
            (df.y_true == 1) & (df.y_pred == 0),
            (df.y_true == 0) & (df.y_pred == 1),
        ],
        ["false_negative", "false_positive"],
        default="correct",
    )

    if kind == "fn":
        pool = df[df.error_type == "false_negative"]
    elif kind == "fp":
        pool = df[df.error_type == "false_positive"]
    else:
        pool = df[df.error_type != "correct"]

    n = min(n_examples, len(pool))
    if n == 0:
        return pool
    sample_idx = rng.choice(pool.index, size=n, replace=False)
    return pool.loc[sample_idx].sort_index()
