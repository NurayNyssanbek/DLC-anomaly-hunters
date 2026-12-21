"""
evaluation.py -- shared metrics, threshold rule and timing helpers for all models.

Owner: Person 2 (Task 3 + Task 6). Person 3 uses the same functions in Task 4/5,
so every model in the report is measured in exactly the same way.

    from evaluation import pr_auc, choose_threshold, compute_metrics, time_inference

Threshold rule (agreed by the team, used for every model):
    the threshold that gives the maximum F1 on the VALIDATION set.
    It is then applied unchanged to the test set (Task 5) -- never tuned on test.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)


def pr_auc(y_true, scores) -> float:
    """Area under the precision-recall curve (average precision). Primary metric."""
    return float(average_precision_score(y_true, scores))


def choose_threshold(y_val, scores_val) -> float:
    """Threshold with the highest F1 on the validation set.

    Same rule and same threshold grid as Person 3's MLP evaluation (Task 5):
    197 candidate thresholds from 0.01 to 0.99, keep the one with the best validation F1.
    """
    y_val = np.asarray(y_val).astype(int)
    scores_val = np.asarray(scores_val)
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, 197):
        pred = scores_val >= t
        tp = int(np.sum(pred & (y_val == 1)))
        fp = int(np.sum(pred & (y_val == 0)))
        fn = int(np.sum(~pred & (y_val == 1)))
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def compute_metrics(y_true, scores, threshold: float) -> dict:
    """All metrics of the comparison table for one model on one split.

    scores: probability (or logit) of class 1 = attack. Prediction = scores >= threshold.
    If a denominator is 0 the metric is 0.0 (same rule as Practice 1, Challenge 1).
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    def div(a, b):
        return float(a / b) if b else 0.0

    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    return {
        "PR_AUC": pr_auc(y_true, scores),
        "ROC_AUC": float(roc_auc_score(y_true, scores)),
        "F1": div(2 * precision * recall, precision + recall),
        "precision": precision,
        "recall": recall,
        "FPR": div(fp, fp + tn),
        "accuracy": div(tp + tn, tp + tn + fp + fn),
        "threshold": float(threshold),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def time_inference(predict_fn, X, n_flows: int = 10_000, repeats: int = 5) -> float:
    """Median wall-clock seconds to score n_flows rows (inference time per 10,000 flows)."""
    Xs = X[:n_flows]
    predict_fn(Xs)                                   # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(Xs)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))
