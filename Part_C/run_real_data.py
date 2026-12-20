"""
Task 4 + Task 5 on the REAL CIC-IDS2017 splits from teammate A's prepare_data.py.

Usage:
    python run_real_data.py                  # full dataset (needs ~8-16 GB RAM, per spec)
    python run_real_data.py --sample 100000  # quick smoke test on a subsample

Point PREPARE_DATA_SRC_DIR below at the folder containing prepare_data.py
(teammate A's src/ folder), or just copy prepare_data.py next to this script.
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Point this at the folder containing prepare_data.py (teammate A's src/),
# or simply copy prepare_data.py into this same folder and delete this line.
# ---------------------------------------------------------------------------
PREPARE_DATA_SRC_DIR = os.environ.get("PREPARE_DATA_SRC_DIR", ".")
sys.path.insert(0, PREPARE_DATA_SRC_DIR)

from prepare_data import prepare_data  # noqa: E402

from training import TrainConfig, run_multi_seed, predict_proba
from metrics_utils import (
    select_threshold_max_f1,
    select_threshold_recall_at_fpr,
    compute_metrics_at_threshold,
    build_comparison_table,
    per_attack_recall,
    inspect_misclassified,
)


def maybe_subsample(X, y, labels, n, seed=42):
    """Random subsample for quick smoke tests on low-RAM machines."""
    if n is None or n >= len(y):
        return X, y, labels
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(y), size=n, replace=False)
    idx.sort()
    return X[idx], y[idx], labels[idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None,
                         help="Subsample each split to this many rows (smoke test only; "
                              "omit for the real, full-size run used in the report).")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    print("=== Loading real CIC-IDS2017 splits via prepare_data() ===")
    d = prepare_data(verbose=False)

    X_train, y_train = d["X_train"], d["y_train"]
    X_val, y_val = d["X_val"], d["y_val"]
    X_test, y_test = d["X_test"], d["y_test"]
    label_test = d["label_test"]

    if args.sample is not None:
        print(f"Subsampling each split to at most {args.sample} rows (smoke test).")
        X_train, y_train, _ = maybe_subsample(X_train, y_train, d["label_train"], args.sample)
        X_val, y_val, _ = maybe_subsample(X_val, y_val, d["label_val"], max(args.sample // 5, 1000))
        X_test, y_test, label_test = maybe_subsample(X_test, y_test, label_test, max(args.sample // 5, 1000))

    print(f"Train/Val/Test sizes: {len(y_train)}/{len(y_val)}/{len(y_test)}")
    print(f"Features: {X_train.shape[1]}")
    print(f"Attack ratio - train: {y_train.mean():.4f}, val: {y_val.mean():.4f}, test: {y_test.mean():.4f}")

    # ---- Task 4: train MLP across seeds ----
    print(f"\n=== Training MLP ({len(args.seeds)} seeds) ===")
    config = TrainConfig(
        hidden_dims=(128, 64),
        dropout=0.3,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=1024,
        max_epochs=args.epochs,
        patience=args.patience,
        device="cpu",
    )
    summary = run_multi_seed(
        X_train, y_train, X_val, y_val, X_test, y_test,
        config=config, seeds=tuple(args.seeds),
    )

    print("\n=== Multi-seed results (test PR-AUC) ===")
    print(f"Mean: {summary['test_metric_mean']:.4f}  Std: {summary['test_metric_std']:.4f}")
    print(f"Parameters: {summary['n_parameters']:,}")
    for r in summary["per_seed"]:
        print(
            f"  seed={r['seed']} best_epoch={r['best_epoch']} "
            f"val_pr_auc={r['best_val_pr_auc']:.4f} test_pr_auc={r['test_metric']:.4f} "
            f"train_time={r['train_time_sec']:.1f}s "
            f"inference/10k={r['inference_time_per_10k_sec']*1000:.2f}ms"
        )

    best_run = max(summary["per_seed"], key=lambda r: r["best_val_pr_auc"])
    model = best_run["model"]

    # ---- Learning curves ----
    history = best_run["history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["train_loss"], label="train loss")
    axes[0].plot(history["val_loss"], label="val loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("BCE loss")
    axes[0].set_title("Loss per epoch"); axes[0].legend()
    axes[1].plot(history["val_pr_auc"], color="green")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Validation PR-AUC")
    axes[1].set_title("Validation PR-AUC per epoch")
    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "learning_curves_real.png")
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved learning curves to {out_path}")

    # ---- Task 5: threshold selection + single test evaluation ----
    print("\n=== Task 5: threshold selection + test evaluation ===")
    val_probs = predict_proba(model, X_val)
    test_probs = predict_proba(model, X_test)

    t_max_f1 = select_threshold_max_f1(y_val, val_probs)
    t_recall_fpr = select_threshold_recall_at_fpr(y_val, val_probs, max_fpr=0.01)
    print(f"Threshold (max F1 on val): {t_max_f1:.3f}")
    print(f"Threshold (max recall @ FPR<=1% on val): {t_recall_fpr:.3f}")

    chosen_threshold = t_max_f1  # swap to t_recall_fpr if your team prefers that rule
    mlp_test_metrics = compute_metrics_at_threshold(y_test, test_probs, chosen_threshold)
    mlp_test_metrics["train_time_sec"] = best_run["train_time_sec"]
    mlp_test_metrics["inference_time_per_10k_sec"] = best_run["inference_time_per_10k_sec"]

    table = build_comparison_table({"MLP": mlp_test_metrics})
    print("\nComparison table (MLP only here; merge in B's baseline rows for the report):")
    print(table.round(4).to_string())

    # ---- Per-attack recall + misclassification inspection ----
    test_preds = (test_probs >= chosen_threshold).astype(int)
    recall_table = per_attack_recall(y_test, test_preds, label_test)
    print("\nPer-attack recall on test set:")
    print(recall_table.to_string(index=False))

    misclassified = inspect_misclassified(y_test, test_preds, label_test, n_examples=10)
    print(f"\nSampled {len(misclassified)} misclassified rows:")
    print(misclassified.to_string())

    print("\n=== Done: MLP trained and evaluated on real CIC-IDS2017 data ===")


if __name__ == "__main__":
    main()
