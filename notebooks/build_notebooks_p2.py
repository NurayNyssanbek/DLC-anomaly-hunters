"""Builds 03_baselines.ipynb (Task 3) and 06_leakage_experiment.ipynb (Task 6).
Person 2. Run once; not part of the pipeline."""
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
import sys, time, json, platform, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import sklearn

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import prepare_data as P
import evaluation as E

SEED = P.SEED
P.set_seeds(SEED)
ART = ROOT / "artifacts"; MODELS = ART / "models"; FIGS = ROOT / "report" / "figures"
for d in (ART, MODELS, FIGS):
    d.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200, "display.max_columns", 30)
print("Seed:", SEED, "| scikit-learn", sklearn.__version__, "| pandas", pd.__version__,
      "| numpy", np.__version__)
print("Hardware:", platform.platform(), "|", platform.processor() or platform.machine(),
      "|", os.cpu_count(), "CPU cores")
"""

# ======================================================================================
# Notebook 3: Task 3 -- Classical baselines
# ======================================================================================
nb3 = nbf.v4.new_notebook()
nb3.cells = [
    md("""
# Task 3 — Classical baselines (Person 2)

**Aim.** Find out whether an MLP is justified by comparing it with a linear model
(logistic regression) and a tree-based model (HistGradientBoosting) under identical conditions.

* Same splits and preprocessing as the MLP: everything comes from `prepare_data()` (Person 1).
* Hyperparameters are chosen **on the validation set only**, by validation PR-AUC.
* Tuning runs on a stratified subsample of the training set; the final models are trained
  on the **full** training set.
* **The test set is not used in this notebook.** It is evaluated once, in Task 5.
"""),
    code(SETUP),
    md("## 1. Data (identical splits for all models)"),
    code("""
d = P.prepare_data()
X_train, y_train = d["X_train"], d["y_train"]
X_val, y_val = d["X_val"], d["y_val"]
label_train = d["label_train"]
print("features after preprocessing:", X_train.shape[1])
for name, X, y in [("train", X_train, y_train), ("val", X_val, y_val)]:
    print(f"{name:<5} {X.shape[0]:>10,} rows | attacks {int(y.sum()):>8,} ({y.mean():.2%})")
"""),
    md("""
## 2. Tuning subsample
The full training set has ~1.5–1.75 million rows, so each tuning run on it would take minutes.
We tune on a stratified subsample (stratified by the original attack label, so rare attacks
are kept) and score every candidate on the **full validation set**.
"""),
    code("""
from sklearn.model_selection import train_test_split

TUNE_N = min(300_000, len(y_train) // 2)
try:
    idx_tune, _ = train_test_split(np.arange(len(y_train)), train_size=TUNE_N,
                                   stratify=label_train, random_state=SEED)
except ValueError:          # a label too rare for stratification -> stratify by y only
    idx_tune, _ = train_test_split(np.arange(len(y_train)), train_size=TUNE_N,
                                   stratify=y_train, random_state=SEED)
X_tune, y_tune = X_train[idx_tune], y_train[idx_tune]
print(f"tuning subsample: {len(y_tune):,} rows, attacks {y_tune.mean():.2%} "
      f"(full train: {y_train.mean():.2%})")


def tune(name, make_model, grid):
    \"\"\"Fit every candidate on the subsample, score it by PR-AUC on the full validation set.\"\"\"
    rows = []
    for params in grid:
        model = make_model(**params)
        t0 = time.perf_counter()
        model.fit(X_tune, y_tune)
        fit_s = time.perf_counter() - t0
        val_pr_auc = E.pr_auc(y_val, model.predict_proba(X_val)[:, 1])
        rows.append({**params, "val_PR_AUC": round(val_pr_auc, 5), "fit_s": round(fit_s, 1)})
        print(f"{name} {params} -> val PR-AUC {val_pr_auc:.5f} ({fit_s:.1f} s)")
    table = pd.DataFrame(rows).sort_values("val_PR_AUC", ascending=False).reset_index(drop=True)
    return table
"""),
    md("""
## 3. Logistic regression
`class_weight="balanced"` gives the attack class a weight inversely proportional to its
frequency, so the model is not rewarded for always predicting BENIGN. We tune the inverse
regularisation strength `C`.
"""),
    code("""
from sklearn.linear_model import LogisticRegression

lr_grid = [{"C": c} for c in [0.001, 0.01, 0.1, 1.0, 10.0]]
lr_table = tune(
    "LogReg",
    lambda C: LogisticRegression(C=C, class_weight="balanced", max_iter=2000,
                                 random_state=SEED),
    lr_grid,
)
lr_table.to_csv(ART / "baseline_tuning_logreg.csv", index=False)
print("\\nLogistic regression -- all values tried (sorted by validation PR-AUC):")
lr_table
""", tag="figA10"),
    md("""
## 4. HistGradientBoosting (tree-based)
Gradient-boosted decision trees on binned features; fast on millions of rows.
We tune the learning rate and the tree size (`max_leaf_nodes`); 200 boosting iterations,
internal early stopping off (so the validation set stays the only selection criterion),
`class_weight="balanced"`.
"""),
    code("""
from sklearn.ensemble import HistGradientBoostingClassifier

hgb_grid = [{"learning_rate": lr, "max_leaf_nodes": n}
            for lr in [0.05, 0.1, 0.2] for n in [31, 63, 127]]
hgb_table = tune(
    "HGB",
    lambda learning_rate, max_leaf_nodes: HistGradientBoostingClassifier(
        learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, max_iter=200,
        early_stopping=False, class_weight="balanced", random_state=SEED),
    hgb_grid,
)
hgb_table.to_csv(ART / "baseline_tuning_hgb.csv", index=False)
print("\\nHistGradientBoosting -- all values tried (sorted by validation PR-AUC):")
hgb_table
""", tag="figA11"),
    md("""
## 5. Final models on the full training set
The best configuration of each model is retrained on the **full** training set.
We record training time, inference time per 10,000 flows and the number of parameters/trees.
"""),
    code("""
best = {
    "LogisticRegression": {"C": float(lr_table.loc[0, "C"])},
    "HistGradientBoosting": {"learning_rate": float(hgb_table.loc[0, "learning_rate"]),
                             "max_leaf_nodes": int(hgb_table.loc[0, "max_leaf_nodes"])},
}
(ART / "baseline_best_params.json").write_text(json.dumps(best, indent=2))

final_models = {
    "LogisticRegression": LogisticRegression(**best["LogisticRegression"], class_weight="balanced",
                                             max_iter=2000, random_state=SEED),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        **best["HistGradientBoosting"], max_iter=200, early_stopping=False,
        class_weight="balanced", random_state=SEED),
}

rows = []
for name, model in final_models.items():
    t0 = time.perf_counter()
    model.fit(X_train, y_train)                       # FULL training set
    fit_s = time.perf_counter() - t0
    infer_s = E.time_inference(lambda X: model.predict_proba(X)[:, 1], X_val)
    size = (model.coef_.size + model.intercept_.size if name == "LogisticRegression"
            else f"{model.n_iter_} trees x <= {model.max_leaf_nodes} leaves")
    rows.append({"model": name, "best_params": best[name],
                 "val_PR_AUC_full_train": round(E.pr_auc(y_val, model.predict_proba(X_val)[:, 1]), 5),
                 "train_time_s": round(fit_s, 1), "inference_s_per_10k": round(infer_s, 4),
                 "size": size})
    joblib.dump(model, MODELS / f"{name}.joblib")
    print(f"{name}: trained on {len(y_train):,} rows in {fit_s:.1f} s")

costs = pd.DataFrame(rows)
costs.to_csv(ART / "baseline_costs.csv", index=False)
costs
"""),
    md("""
## 6. Validation precision–recall curves
Shown on the **validation** set only (the test set is reserved for Task 5).
"""),
    code("""
from sklearn.metrics import precision_recall_curve

fig, ax = plt.subplots(figsize=(6, 4.5))
for name, model in final_models.items():
    s = model.predict_proba(X_val)[:, 1]
    p, r, _ = precision_recall_curve(y_val, s)
    ax.plot(r, p, label=f"{name} (PR-AUC {E.pr_auc(y_val, s):.4f})")
ax.set_xlabel("Recall (fraction of attacks detected)")
ax.set_ylabel("Precision (fraction of alerts that are attacks)")
ax.set_title("Validation precision-recall curves, baselines")
ax.grid(alpha=0.3); ax.legend(loc="lower left")
fig.tight_layout(); fig.savefig(FIGS / "fig_val_pr_curves_baselines.png", dpi=200)
plt.show()
"""),
    md("""
**Outputs for the team**

* `artifacts/models/LogisticRegression.joblib`, `artifacts/models/HistGradientBoosting.joblib` —
  Person 3 loads these in Task 5, chooses each threshold with `E.choose_threshold` on validation
  and evaluates them once on the test set together with the MLP.
* `artifacts/baseline_tuning_*.csv`, `baseline_best_params.json`, `baseline_costs.csv`.
"""),
]

# ======================================================================================
# Notebook 6: Task 6 -- Leakage experiment
# ======================================================================================
nb6 = nbf.v4.new_notebook()
nb6.cells = [
    md("""
# Task 6 — Leakage experiment (Person 2)

**Aim.** Measure how much a leaky pipeline inflates the results.

The *naive* pipeline differs from the clean one in exactly the three leakage routes named in
the assignment, and in nothing else:

| Step | Clean pipeline (Tasks 2–5) | Naive pipeline (this notebook) |
|---|---|---|
| Duplicates | removed **before** the split | **kept** |
| Imputer / log1p / scaler | fitted on **train only** | fitted on **all rows** |
| Split | 70/15/15 of the deduplicated rows | 70/15/15 of the **raw** rows |

Columns, label repair, Inf/negative-value handling, model, hyperparameters and the threshold
rule are the same, so the difference in the metrics is caused by leakage alone.

**These naive numbers are NOT results.** They only show how much leakage inflates them.
"""),
    code(SETUP),
    md("## 1. Naive pipeline"),
    code("""
# 1) all raw rows -- same column and value handling as the clean pipeline (stateless steps)
raw = P.load_raw_no_dedup()
df = P.drop_label_missing(raw)
df, _ = P.drop_redundant_columns(df, verbose=False)
df = P.repair_labels(df)
df = P.fix_values(df)
del raw
# NOTE: P.deduplicate(...) is deliberately NOT called  -> leakage route 1
feats = P.feature_columns(df)
X_all = df[feats]
y_all = (df[P.LABEL_COL] != "BENIGN").astype("int8").to_numpy()
labels_all = df[P.LABEL_COL].to_numpy()
print(f"naive data: {len(df):,} rows (duplicates kept), {len(feats)} features")

# 2) random stratified 70/15/15 split of the RAW rows (same function and seed as clean)
idx = P.split_indices(labels_all, P.SEED)

# 3) preprocessing fitted on ALL rows, incl. validation and test  -> leakage route 2
naive_pre = P.build_preprocessor().fit(X_all)
Xn = {k: naive_pre.transform(X_all.iloc[v]).astype("float32") for k, v in idx.items()}
yn = {k: y_all[v] for k, v in idx.items()}
for k in ("train", "val", "test"):
    print(f"{k:<5} {len(yn[k]):>10,} rows | attacks {yn[k].mean():.2%}")
""", tag="figA20"),
    md("## 2. How many test rows have an exact copy in the training set?"),
    code("""
h = P.row_hashes(X_all).to_numpy()                 # hash of the feature vector of every row
h_train = set(h[idx["train"]].tolist())
copies_test = int(np.isin(h[idx["test"]], list(h_train)).sum())
copies_val = int(np.isin(h[idx["val"]], list(h_train)).sum())
n_test, n_val = len(idx["test"]), len(idx["val"])
print(f"duplicate rows in the naive data:          {int(pd.Series(h).duplicated().sum()):>9,}")
print(f"test rows with an exact copy in train:     {copies_test:>9,} of {n_test:,} "
      f"({copies_test / n_test:.1%})")
print(f"validation rows with an exact copy in train: {copies_val:>7,} of {n_val:,} "
      f"({copies_val / n_val:.1%})")
print("clean pipeline (Task 2, Fig. A9): 0 shared feature vectors between any two splits")
""", tag="figA21"),
    md("""
## 3. Same model, same settings
The best HistGradientBoosting configuration from Task 3, same threshold rule
(maximum F1 on the validation split), evaluated on the naive test split.
"""),
    code("""
from sklearn.ensemble import HistGradientBoostingClassifier

best = json.loads((ART / "baseline_best_params.json").read_text())["HistGradientBoosting"]
naive_model = HistGradientBoostingClassifier(**best, max_iter=200, early_stopping=False,
                                             class_weight="balanced", random_state=SEED)
t0 = time.perf_counter()
naive_model.fit(Xn["train"], yn["train"])
print(f"trained on {len(yn['train']):,} naive rows in {time.perf_counter() - t0:.1f} s, params {best}")

s_val = naive_model.predict_proba(Xn["val"])[:, 1]
s_test = naive_model.predict_proba(Xn["test"])[:, 1]
thr = E.choose_threshold(yn["val"], s_val)
naive_metrics = E.compute_metrics(yn["test"], s_test, thr)
pd.Series(naive_metrics, name="naive pipeline, test split")
"""),
    md("""
## 4. Naive vs clean
The clean numbers are the HistGradientBoosting row of the Task 5 test table
(`artifacts/test_metrics.csv`, written by Person 3). They are read from that file instead of
being recomputed, so the clean test set is still used only once.
"""),
    code("""
clean_file = ART / "test_metrics.csv"
assert clean_file.exists(), "Run the Task 5 notebook first (it writes artifacts/test_metrics.csv)."
clean_row = pd.read_csv(clean_file).set_index("model").loc["HistGradientBoosting"]

cols = ["PR_AUC", "ROC_AUC", "F1", "precision", "recall", "FPR", "accuracy"]
cmp = pd.DataFrame({"naive (leaky)": pd.Series(naive_metrics)[cols].astype(float),
                    "clean": clean_row[cols].astype(float)})
cmp["naive - clean"] = cmp["naive (leaky)"] - cmp["clean"]
cmp.loc["test rows with a copy in train", :] = [copies_test, 0, copies_test]
cmp.to_csv(ART / "leakage_naive_vs_clean.csv")
cmp.style.format("{:.5f}").format("{:,.0f}", subset=pd.IndexSlice[["test rows with a copy in train"], :])
""", tag="figA22"),
    code("""
fig, ax = plt.subplots(figsize=(7, 4))
m = ["PR_AUC", "F1", "precision", "recall"]
x = np.arange(len(m))
ax.bar(x - 0.2, cmp.loc[m, "naive (leaky)"], 0.4, label="naive (leaky)")
ax.bar(x + 0.2, cmp.loc[m, "clean"], 0.4, label="clean")
ax.set_xticks(x, m); ax.set_ylabel("Score (0-1)")
ax.set_ylim(max(0, cmp.loc[m].min().min() - 0.05), 1.0)
ax.set_title("HistGradientBoosting on the test split: naive vs clean pipeline")
ax.grid(axis="y", alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(FIGS / "fig_leakage_naive_vs_clean.png", dpi=200)
plt.show()
"""),
]

nbf.write(nb3, HERE / "03_baselines.ipynb")
nbf.write(nb6, HERE / "06_leakage_experiment.ipynb")
print("written 03_baselines.ipynb and 06_leakage_experiment.ipynb")
