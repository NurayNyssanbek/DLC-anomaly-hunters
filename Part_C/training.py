"""
Task 4: training loop, early stopping on validation PR-AUC, multi-seed runs,
parameter count and timing.

Design choices (write these in the report / be ready to explain at defence):
- pos_weight in BCEWithLogitsLoss is set to n_negative / n_positive on the
  TRAINING set only (never on val/test), so the loss rebalances toward the
  minority (attack) class without ever touching held-out data.
- Early stopping monitors validation PR-AUC (not loss, not accuracy) because
  PR-AUC is the assignment's primary metric and is far more informative than
  accuracy on this heavily imbalanced task. We never look at the test set
  during training or model selection.
- Random seeds for Python's `random`, NumPy and PyTorch are all fixed
  per run, and the full experiment is repeated for 3+ seeds.
"""

import copy
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

from mlp_model import MLPClassifier


def set_seed(seed: int) -> None:
    """Fix seeds for Python, NumPy and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    hidden_dims: tuple = (128, 64)
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 1024
    max_epochs: int = 100
    patience: int = 10          # epochs without val PR-AUC improvement
    min_delta: float = 1e-4     # minimum improvement to reset patience
    device: str = "cpu"


@dataclass
class TrainResult:
    model: nn.Module
    history: dict = field(default_factory=dict)   # per-epoch train/val curves
    best_epoch: int = 0
    best_val_pr_auc: float = 0.0
    train_time_sec: float = 0.0
    n_parameters: int = 0


def _make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    X_t = torch.as_tensor(X, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.float32)
    ds = TensorDataset(X_t, y_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_one_run(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: TrainConfig,
    seed: int,
) -> TrainResult:
    """
    Train a single MLP to convergence with early stopping on validation
    PR-AUC. Returns the best checkpoint (by validation PR-AUC), not the
    last epoch's weights.
    """
    set_seed(seed)
    device = torch.device(config.device)

    input_dim = X_train.shape[1]
    model = MLPClassifier(
        input_dim=input_dim,
        hidden_dims=config.hidden_dims,
        dropout=config.dropout,
    ).to(device)

    # pos_weight computed from the TRAINING split only.
    n_pos = float((y_train == 1).sum())
    n_neg = float((y_train == 0).sum())
    pos_weight_value = n_neg / max(n_pos, 1.0)
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )

    train_loader = _make_loader(X_train, y_train, config.batch_size, shuffle=True)
    # Larger batch for validation is fine; no gradient needed.
    val_loader = _make_loader(X_val, y_val, batch_size=4096, shuffle=False)

    history = {"train_loss": [], "val_loss": [], "val_pr_auc": []}
    best_val_pr_auc = -np.inf
    best_state = None
    best_epoch = -1
    epochs_without_improvement = 0

    start_time = time.time()

    for epoch in range(config.max_epochs):
        # ---- train ----
        model.train()
        running_loss, n_seen = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
            n_seen += xb.size(0)
        train_loss = running_loss / n_seen

        # ---- validate ----
        model.eval()
        val_running_loss, n_val = 0.0, 0
        all_logits, all_targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_running_loss += loss.item() * xb.size(0)
                n_val += xb.size(0)
                all_logits.append(logits.cpu())
                all_targets.append(yb.cpu())
        val_loss = val_running_loss / n_val

        val_probs = torch.sigmoid(torch.cat(all_logits)).numpy()
        val_targets = torch.cat(all_targets).numpy()
        val_pr_auc = average_precision_score(val_targets, val_probs)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_pr_auc"].append(val_pr_auc)

        improved = val_pr_auc > best_val_pr_auc + config.min_delta
        if improved:
            best_val_pr_auc = val_pr_auc
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"[seed {seed}] epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_pr_auc={val_pr_auc:.4f} "
            f"(best={best_val_pr_auc:.4f} @ {best_epoch})"
        )

        if epochs_without_improvement >= config.patience:
            print(f"[seed {seed}] early stopping at epoch {epoch}")
            break

    train_time_sec = time.time() - start_time

    # Restore best checkpoint (never the last epoch's possibly-overfit weights).
    assert best_state is not None, "Training produced no checkpoint."
    model.load_state_dict(best_state)

    return TrainResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_val_pr_auc=best_val_pr_auc,
        train_time_sec=train_time_sec,
        n_parameters=model.num_parameters(),
    )


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device: str = "cpu", batch_size: int = 4096) -> np.ndarray:
    """Return predicted probabilities (sigmoid of logits) for X."""
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    probs = []
    for start in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[start:start + batch_size], dtype=torch.float32, device=dev)
        logits = model(xb)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)


def measure_inference_time_per_10k(
    model: nn.Module, X_sample: np.ndarray, device: str = "cpu", n_repeats: int = 5
) -> float:
    """
    Measures wall-clock inference time, normalised to 10,000 flows, by
    repeatedly running inference over X_sample and scaling.
    """
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    x_t = torch.as_tensor(X_sample, dtype=torch.float32, device=dev)

    # Warm-up run (excluded from timing).
    with torch.no_grad():
        _ = model(x_t)

    times = []
    with torch.no_grad():
        for _ in range(n_repeats):
            t0 = time.time()
            _ = model(x_t)
            times.append(time.time() - t0)
    mean_time_for_sample = float(np.mean(times))
    time_per_10k = mean_time_for_sample * (10_000 / len(X_sample))
    return time_per_10k


def run_multi_seed(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: TrainConfig,
    seeds=(0, 1, 2),
    test_metric_fn=None,
) -> dict:
    """
    Trains the same configuration across multiple seeds and collects the
    requested test-set metric for each, so you can report mean +/- std
    (Task 4, step 5).

    test_metric_fn: callable(y_true, y_prob) -> float. Defaults to PR-AUC.
    """
    if test_metric_fn is None:
        test_metric_fn = average_precision_score

    results = []
    for seed in seeds:
        res = train_one_run(X_train, y_train, X_val, y_val, config, seed=seed)
        test_probs = predict_proba(res.model, X_test, device=config.device)
        test_score = test_metric_fn(y_test, test_probs)
        inf_time = measure_inference_time_per_10k(
            res.model, X_test[: min(10_000, len(X_test))], device=config.device
        )
        results.append(
            {
                "seed": seed,
                "best_epoch": res.best_epoch,
                "best_val_pr_auc": res.best_val_pr_auc,
                "test_metric": test_score,
                "train_time_sec": res.train_time_sec,
                "inference_time_per_10k_sec": inf_time,
                "n_parameters": res.n_parameters,
                "history": res.history,
                "model": res.model,
            }
        )

    test_scores = np.array([r["test_metric"] for r in results])
    summary = {
        "per_seed": results,
        "test_metric_mean": float(test_scores.mean()),
        "test_metric_std": float(test_scores.std(ddof=0)),
        "n_parameters": results[0]["n_parameters"],
    }
    return summary
