"""Builds 05_test_evaluation_all_models.ipynb (Task 5 for all models). Person 2.
Run once; not part of the pipeline."""
import nbformat as nbf
from pathlib import Path

HERE = Path(__file__).parent


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s, tag=None):
    c = nbf.v4.new_code_cell(s.strip())
    if tag:
        c.metadata["tags"] = [tag]
    return c


SETUP = """
import sys, time, json, platform, os, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import torch
from sklearn.metrics import ConfusionMatrixDisplay
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))       # prepare_data, evaluation (shared)
sys.path.append(str(ROOT / "Part_C"))       # Person 3's MLP code (Task 4)
import prepare_data as P
import evaluation as E
from mlp_model import MLPClassifier
from training import TrainConfig, train_one_run, predict_proba

SEED = P.SEED
P.set_seeds(SEED)
ART = ROOT / "artifacts"; MODELS = ART / "models"; FIGS = ROOT / "report" / "figures"
for d_ in (ART, MODELS, FIGS):
    d_.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200, "display.max_columns", 30)
print("torch", torch.__version__, "| pandas", pd.__version__, "| numpy", np.__version__)
print("Hardware:", platform.platform(), "|", platform.processor() or platform.machine(),
      "|", os.cpu_count(), "CPU cores")
"""

nb = nbf.v4.new_notebook()
nb.cells = [
    md("""
# Task 5 — Evaluation, comparison and error analysis (all models)

Compares the three models on the **untouched test set**:
logistic regression and HistGradientBoosting (Task 3, `notebooks/03_baselines.ipynb`) and the MLP
(Task 4, code in `Part_C/`).

* The MLP uses exactly the Task 4 code and configuration (`Part_C/training.py`, hidden layers 128-64,
  dropout 0.3, Adam lr 1e-3, weight decay 1e-4, early stopping on validation PR-AUC, seeds 0/1/2).
  The Task 4 notebook keeps the trained model only in memory, so the runs are repeated here and the
  checkpoints are saved to `artifacts/models/` (later runs load them instead of retraining).
* Seeds are compared on the **validation** set; the seed with the best validation PR-AUC is used.
* One threshold per model is chosen on the **validation** set (rule: maximum F1, grid 0.01–0.99,
  `E.choose_threshold`) and applied unchanged to the test set.
* **The test set is used once**, in section 3. Everything before it uses train/validation only.
"""),
    code(SETUP),
    md("## 1. Data (same splits as all other tasks)"),
    code("""
d = P.prepare_data()
X_train, y_train = d["X_train"], d["y_train"]
X_val, y_val = d["X_val"], d["y_val"]
X_test, y_test = d["X_test"], d["y_test"]
label_test = d["label_test"]
raw_test = d["raw_test"].reset_index(drop=True)      # cleaned, untransformed test flows (same order)
for k, y in [("train", y_train), ("val", y_val), ("test", y_test)]:
    print(f"{k:<5} {len(y):>10,} rows | attacks {int(y.sum()):>8,} ({y.mean():.2%})")
"""),
    md("""
## 2. MLP from Task 4 (validation only)
Same configuration and seeds as Task 4. Mean and standard deviation over the seeds are reported on
the **validation** set, so the test set is not used for model selection.
"""),
    code("""
config = TrainConfig(hidden_dims=(128, 64), dropout=0.3, lr=1e-3, weight_decay=1e-4,
                     batch_size=1024, max_epochs=100, patience=10, device="cpu")
SEEDS = (0, 1, 2)
n_features = X_train.shape[1]
mlp_runs = []
for seed in SEEDS:
    ckpt, meta_file = MODELS / f"MLP_seed{seed}.pt", MODELS / f"MLP_seed{seed}.json"
    if ckpt.exists() and meta_file.exists():                  # trained before -> load
        model = MLPClassifier(n_features, config.hidden_dims, config.dropout)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        meta = json.loads(meta_file.read_text())
        print(f"seed {seed}: loaded checkpoint")
    else:                                                     # train with the Task 4 code
        res = train_one_run(X_train, y_train, X_val, y_val, config, seed=seed)
        model = res.model
        meta = {"best_epoch": int(res.best_epoch), "best_val_pr_auc": float(res.best_val_pr_auc),
                "train_time_s": float(res.train_time_sec)}
        torch.save(model.state_dict(), ckpt)
        meta_file.write_text(json.dumps(meta, indent=2))
    mlp_runs.append({"seed": seed, "model": model, **meta})

seed_table = pd.DataFrame([{k: v for k, v in r.items() if k != "model"} for r in mlp_runs])
print(seed_table.round(5).to_string(index=False))
print(f"\\nValidation PR-AUC over {len(SEEDS)} seeds: mean {seed_table.best_val_pr_auc.mean():.5f}, "
      f"std {seed_table.best_val_pr_auc.std(ddof=0):.5f}")
best_mlp = max(mlp_runs, key=lambda r: r["best_val_pr_auc"])
print(f"MLP used below: seed {best_mlp['seed']} (highest validation PR-AUC), "
      f"{best_mlp['model'].num_parameters():,} parameters")
"""),
    md("## 3. Thresholds on validation, then one evaluation on the test set"),
    code("""
costs = pd.read_csv(ART / "baseline_costs.csv").set_index("model")
models = {
    "LogisticRegression": joblib.load(MODELS / "LogisticRegression.joblib"),
    "HistGradientBoosting": joblib.load(MODELS / "HistGradientBoosting.joblib"),
    "MLP": best_mlp["model"],
}
score = {   # probability of "attack" for each model
    "LogisticRegression": lambda X: models["LogisticRegression"].predict_proba(X)[:, 1],
    "HistGradientBoosting": lambda X: models["HistGradientBoosting"].predict_proba(X)[:, 1],
    "MLP": lambda X: predict_proba(models["MLP"], X),
}
train_time = {"LogisticRegression": float(costs.loc["LogisticRegression", "train_time_s"]),
              "HistGradientBoosting": float(costs.loc["HistGradientBoosting", "train_time_s"]),
              "MLP": float(best_mlp["train_time_s"])}

# 3a) threshold per model, chosen on VALIDATION
thresholds = {name: E.choose_threshold(y_val, score[name](X_val)) for name in models}

# 3b) the single evaluation on the TEST set
test_scores, rows = {}, []
for name in models:
    test_scores[name] = score[name](X_test)
    r = E.compute_metrics(y_test, test_scores[name], thresholds[name])
    r.update(model=name, train_time_s=train_time[name],
             inference_s_per_10k=E.time_inference(score[name], X_test))
    rows.append(r)
test_table = pd.DataFrame(rows).set_index("model")
test_table.to_csv(ART / "test_metrics.csv")

cols = ["PR_AUC", "F1", "precision", "recall", "FPR", "ROC_AUC",
        "train_time_s", "inference_s_per_10k", "threshold"]
print("Test set, evaluated once (threshold chosen on validation):")
test_table[cols].style.format("{:.5f}").format("{:.1f}", subset=["train_time_s"]) \\
    .format("{:.4f}", subset=["inference_s_per_10k"]).format("{:.3f}", subset=["threshold"])
""", tag="figA17"),
    md("## 4. Confusion matrix of the best model"),
    code("""
best = test_table["PR_AUC"].idxmax()
pred_best = (test_scores[best] >= thresholds[best]).astype(int)
fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay.from_predictions(y_test, pred_best, display_labels=["BENIGN", "ATTACK"],
                                        values_format=",d", cmap="Blues", colorbar=False, ax=ax)
ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
ax.set_title(f"{best}, test set (threshold {thresholds[best]:.3f})")
fig.tight_layout(); fig.savefig(FIGS / "fig_confusion_matrix_best_model.png", dpi=200)
plt.show()
r = test_table.loc[best]
print(f"Best model by test PR-AUC: {best}")
print(f"TN={int(r.TN):,}  FP={int(r.FP):,}  FN={int(r.FN):,}  TP={int(r.TP):,}")
""", tag="figA18"),
    md("""
## 5. Recall per attack label, with the number of test examples
Heartbleed, SQL Injection and Infiltration have only a few test examples: they are reported as
counts (detected / total) and no conclusions are drawn from them.
"""),
    code("""
RARE = {"Heartbleed", "Web Attack - Sql Injection", "Infiltration"}
attack = y_test == 1
per_label = pd.DataFrame({"label": label_test[attack]})
for name in models:
    per_label[name] = (test_scores[name][attack] >= thresholds[name]).astype(int)
g = per_label.groupby("label")
recall_table = pd.DataFrame({"test examples": g.size()})
for name in models:
    det = g[name].sum()
    recall_table[f"{name} detected"] = det.astype(str) + " / " + recall_table["test examples"].astype(str)
    recall_table[f"{name} recall"] = (det / recall_table["test examples"]).round(4)
rare = recall_table.index.str.lower().isin({x.lower() for x in RARE})
recall_table.loc[rare, [c for c in recall_table if c.endswith("recall")]] = np.nan   # counts only
recall_table = recall_table.sort_values("test examples", ascending=False)
recall_table.to_csv(ART / "test_recall_per_attack.csv")
print("Recall per attack label on the test set (rare labels: counts only, recall left empty):")
recall_table
""", tag="figA19"),
    md("""
## 6. Error analysis of the best model
Which attacks are missed (false negatives), which benign flows raise alarms (false positives),
and what these flows have in common. Feature values are the cleaned, **untransformed** values.
"""),
    code("""
err = pd.DataFrame({"label": label_test, "y": y_test, "pred": pred_best, "score": test_scores[best]})
err["type"] = np.select([(err.y == 1) & (err.pred == 0), (err.y == 0) & (err.pred == 1)],
                        ["false negative", "false positive"], "correct")
fn_per_label = (err[err.type == "false negative"].groupby("label").size()
                .rename("missed").to_frame()
                .join(err[err.y == 1].groupby("label").size().rename("total")))
fn_per_label["missed share"] = (fn_per_label.missed / fn_per_label.total).round(3)
print(f"{best}: {int((err.type == 'false negative').sum()):,} missed attacks, "
      f"{int((err.type == 'false positive').sum()):,} false alarms")
print("\\nMissed attacks per label:")
print(fn_per_label.sort_values("missed", ascending=False).to_string())
"""),
    code("""
wanted = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets",
          "Total Length of Fwd Packets", "Flow Bytes/s", "Flow Packets/s",
          "Fwd Packet Length Mean", "Init_Win_bytes_forward", "Init_Win_bytes_backward"]
show = [c for c in wanted if c in raw_test.columns] or P.feature_columns(raw_test)[:8]

rng = np.random.default_rng(SEED)
fn_idx = err.index[err.type == "false negative"].to_numpy()
fp_idx = err.index[err.type == "false positive"].to_numpy()
pick = np.concatenate([rng.choice(fn_idx, min(10, len(fn_idx)), replace=False),
                       rng.choice(fp_idx, min(5, len(fp_idx)), replace=False)])
examples = pd.concat([err.loc[pick, ["type", "label", "score"]], raw_test.loc[pick, show]], axis=1)
print(f"{len(pick)} misclassified test flows of {best} (10 false negatives + 5 false positives):")
examples.sort_values(["type", "label"]).round(3)
"""),
    code("""
# What do the missed attacks have in common? Median feature values per group.
groups = {
    "missed attacks (FN)": err.type == "false negative",
    "detected attacks (TP)": (err.y == 1) & (err.pred == 1),
    "false alarms (FP)": err.type == "false positive",
    "benign, correct (TN)": (err.y == 0) & (err.pred == 0),
}
medians = pd.DataFrame({k: raw_test.loc[m.to_numpy(), show].median() for k, m in groups.items()})
print("Median feature values per group (untransformed):")
medians.round(2)
"""),
    md("## 7. False alarms per day and computational cost"),
    code("""
FLOWS_PER_DAY = 1_000_000
soc = test_table[["FPR", "recall", "PR_AUC", "train_time_s", "inference_s_per_10k"]].copy()
soc["false alarms / day (1M flows)"] = (soc.FPR * FLOWS_PER_DAY).round(0).astype(int)
soc["inference vs fastest"] = (soc.inference_s_per_10k / soc.inference_s_per_10k.min()).round(1)
soc.to_csv(ART / "test_soc_cost_summary.csv")
print("If all 1,000,000 daily flows were benign, the FPR translates into these false alarms per day.")
soc
"""),
    md("""
**Outputs:** `artifacts/test_metrics.csv` (used by Task 6), `test_recall_per_attack.csv`,
`test_soc_cost_summary.csv`, `report/figures/fig_confusion_matrix_best_model.png`,
MLP checkpoints in `artifacts/models/` (not committed).
Screenshots: Fig. A17 (test metric table), Fig. A18 (confusion matrix), Fig. A19 (recall per label).
"""),
]

nbf.write(nb, HERE / "05_test_evaluation_all_models.ipynb")
print("written 05_test_evaluation_all_models.ipynb")
