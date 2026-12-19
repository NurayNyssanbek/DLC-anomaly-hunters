"""Builds 01_data_audit.ipynb and 02_cleaning_and_splits.ipynb (run once; not part of the pipeline)."""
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
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import prepare_data as P

P.set_seeds(P.SEED)
pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 120)
print("Seed:", P.SEED, "| pandas", pd.__version__, "| numpy", np.__version__)
"""

# ======================================================================================
# Notebook 1: Task 1 -- Data audit
# ======================================================================================
nb1 = nbf.v4.new_notebook()
nb1.cells = [
    md("""
# Task 1 — Data Audit of CIC-IDS2017 (MachineLearningCSV)
DLC Assignment 1 · Person 1 (data).

The audit **only describes** the raw data. Nothing is changed here and no feature is chosen by
its relationship with the label. Every problem found here is fixed in `02_cleaning_and_splits.ipynb`.
"""),
    code(SETUP),
    md("## 0. Reproducibility: archive checksum and seed"),
    code("""
expected, actual, ok = P.verify_md5()
print(f"Archive : {P.ARCHIVE.name}")
print(f"Expected: {expected}  (from {P.ARCHIVE_MD5.name})")
print(f"Actual  : {actual}")
print("MD5 OK" if ok else "MD5 MISMATCH")
assert ok, "Archive is corrupted or not the official one"
print(f"SEED = {P.SEED}  (NumPy, Python random, PyTorch; random_state in scikit-learn)")
"""),
    md("## 1. Load all eight files\nColumn names are stripped, a `day` column records the source file, numeric columns are read as `float32`."),
    code("""
t0 = time.time()
raw = P.load_raw()
FEATS = P.feature_columns(raw)
print(f"\\nLoaded in {time.time()-t0:.1f} s")
print(f"Rows: {len(raw):,} | feature columns: {len(FEATS)} | memory: {raw.memory_usage(deep=True).sum()/1e9:.2f} GB")
print("Numeric dtypes:", raw[FEATS].dtypes.value_counts().to_dict())
"""),
    md("## 2. Label distribution per day and per attack label"),
    code("""
per_day = pd.crosstab(raw["Label"], raw["day"], margins=True, margins_name="Total")
display(per_day)

# Figure: flows per day, benign vs attack (log scale)
is_attack = raw["Label"] != "BENIGN"
counts = pd.crosstab(raw["day"], is_attack.map({False: "BENIGN", True: "Attack"}))[["BENIGN", "Attack"]]
ax = counts.plot(kind="bar", figsize=(9, 4), logy=True, color=["#4C72B0", "#DD8452"])
ax.set_xlabel("Capture session (day)")
ax.set_ylabel("Number of flows (log scale)")
ax.set_title("CIC-IDS2017: benign and attack flows per capture session")
ax.legend(title="Class", loc="upper left", bbox_to_anchor=(1.01, 1.0))
plt.xticks(rotation=30, ha="right"); plt.tight_layout()
(ROOT / "report" / "figures").mkdir(parents=True, exist_ok=True)
plt.savefig(ROOT / "report" / "figures" / "fig_label_distribution_per_day.png", dpi=200)
plt.show()
""", tag="figA1"),
    code("""
per_label = raw["Label"].value_counts().rename("flows").to_frame()
per_label["share_%"] = (100 * per_label["flows"] / len(raw)).round(4)
per_label["binary"] = np.where(per_label.index == "BENIGN", 0, 1)
display(per_label)
print(f"Attack share overall: {100*is_attack.mean():.2f} %")
"""),
    md("## 3. Duplicates and conflicting labels\n"
       "*Exact duplicate* = same values in all features **and** the same label (day ignored).  \n"
       "*Conflicting duplicate* = same feature vector that appears with more than one label."),
    code("""
h = P.row_hashes(raw[FEATS])                          # 64-bit hash of every feature vector
key = pd.DataFrame({"h": h.to_numpy(), "Label": raw["Label"].to_numpy(), "day": raw["day"].to_numpy()})

# exact duplicates (features + label), counted as rows that repeat an earlier row
exact_dup = key.duplicated(subset=["h", "Label"], keep="first")
n_exact = int(exact_dup.sum())
n_groups_with_copies = int(key.loc[key.duplicated(subset=["h", "Label"], keep=False)].drop_duplicates(["h", "Label"]).shape[0])

# conflicting duplicates: one feature vector, several labels
labels_per_vec = key.groupby("h")["Label"].nunique()
conf_vecs = labels_per_vec[labels_per_vec > 1].index
conf_rows = key["h"].isin(conf_vecs)
binary = (key["Label"] != "BENIGN")
bin_per_vec = binary.groupby(key["h"]).nunique()
n_conf_benign_vs_attack = int((bin_per_vec > 1).sum())

# duplicates that cross capture sessions
days_per_dupgroup = key.groupby(["h", "Label"])["day"].nunique()

print(f"Total rows                                  : {len(raw):>10,}")
print(f"Exact duplicate rows (repeat an earlier row): {n_exact:>10,}  ({100*n_exact/len(raw):.2f} %)")
print(f"Distinct rows that have at least one copy   : {n_groups_with_copies:>10,}")
print(f"Duplicate groups spanning >1 day            : {int((days_per_dupgroup > 1).sum()):>10,}")
print(f"Conflicting feature vectors (>1 label)      : {len(conf_vecs):>10,}")
print(f"  of which BENIGN vs attack                 : {n_conf_benign_vs_attack:>10,}")
print(f"Rows involved in conflicts                  : {int(conf_rows.sum()):>10,}  ({100*conf_rows.mean():.3f} %)")
print(f"Unique rows after exact dedup               : {len(raw)-n_exact:>10,}")
""", tag="figA2"),
    md("### Duplicates and conflicts per day and per label"),
    code("""
inf_any = np.isinf(raw[FEATS].to_numpy()).any(axis=1)
nan_any = raw[FEATS].isna().any(axis=1).to_numpy()
neg_any = (raw[FEATS] < 0).any(axis=1).to_numpy()

issues_by_day = pd.DataFrame({
    "rows": raw.groupby("day", observed=True).size(),
    "exact_dup_rows": pd.Series(exact_dup.to_numpy()).groupby(raw["day"], observed=True).sum(),
    "conflict_rows": pd.Series(conf_rows.to_numpy()).groupby(raw["day"], observed=True).sum(),
    "rows_with_NaN": pd.Series(nan_any).groupby(raw["day"], observed=True).sum(),
    "rows_with_Inf": pd.Series(inf_any).groupby(raw["day"], observed=True).sum(),
    "rows_with_negative": pd.Series(neg_any).groupby(raw["day"], observed=True).sum(),
})
issues_by_day["dup_%"] = (100 * issues_by_day["exact_dup_rows"] / issues_by_day["rows"]).round(2)
issues_by_day.loc["Total"] = issues_by_day.sum(numeric_only=True)
issues_by_day.loc["Total", "dup_%"] = round(100 * n_exact / len(raw), 2)
count_cols = [c for c in issues_by_day.columns if c != "dup_%"]
issues_by_day[count_cols] = issues_by_day[count_cols].astype("int64")
display(issues_by_day)

issues_by_label = pd.DataFrame({
    "rows": raw.groupby("Label").size(),
    "exact_dup_rows": pd.Series(exact_dup.to_numpy()).groupby(raw["Label"].to_numpy()).sum(),
    "conflict_rows": pd.Series(conf_rows.to_numpy()).groupby(raw["Label"].to_numpy()).sum(),
    "rows_with_NaN": pd.Series(nan_any).groupby(raw["Label"].to_numpy()).sum(),
    "rows_with_Inf": pd.Series(inf_any).groupby(raw["Label"].to_numpy()).sum(),
})
issues_by_label["unique_rows_left"] = issues_by_label["rows"] - issues_by_label["exact_dup_rows"]
issues_by_label["dup_%"] = (100 * issues_by_label["exact_dup_rows"] / issues_by_label["rows"]).round(2)
display(issues_by_label.sort_values("rows", ascending=False))
""", tag="figA3"),
    md("## 4. NaN and Infinity per column"),
    code("""
X = raw[FEATS]
nan_inf = pd.DataFrame({
    "NaN": X.isna().sum(),
    "+Inf": np.isposinf(X.to_numpy()).sum(axis=0),
    "-Inf": np.isneginf(X.to_numpy()).sum(axis=0),
}, index=FEATS)
nan_inf = nan_inf[(nan_inf > 0).any(axis=1)]
display(nan_inf)
nan_inf_by_day = pd.DataFrame({c: (X[c].isna() | np.isinf(X[c])).groupby(raw["day"], observed=True).sum() for c in nan_inf.index})
display(nan_inf_by_day.T.rename_axis("NaN or Inf per day"))
"""),
    md("## 5. Negative values in columns that cannot be negative\n"
       "All CICFlowMeter features are counts, sizes, durations, inter-arrival times, rates, window sizes or flags, "
       "so none of them can be negative physically."),
    code("""
neg = (X < 0).sum()
neg = neg[neg > 0].sort_values(ascending=False).rename("negative_values").to_frame()
neg["min_value"] = X[neg.index].min()
neg["share_%"] = (100 * neg["negative_values"] / len(X)).round(3)
display(neg)
neg_by_day = pd.DataFrame({c: (X[c] < 0).groupby(raw["day"], observed=True).sum() for c in neg.index}).T
display(neg_by_day)
"""),
    md("## 6. Constant columns and columns identical to another column"),
    code("""
nunique = X.nunique(dropna=False)
constant_cols = nunique[nunique == 1].index.tolist()
ident_groups = P.identical_column_groups(raw, FEATS)
print(f"Constant columns ({len(constant_cols)}):")
for c in constant_cols:
    print(f"   {c:<25} value = {X[c].iloc[0]}")
print(f"\\nGroups of identical columns ({len(ident_groups)}):")
for g in ident_groups:
    print("   " + "  ==  ".join(g))
"""),
    md("## 7. Label strings: encoding problems"),
    code("""
labels = pd.Series(raw["Label"].unique(), name="label")
bad = labels[labels.map(lambda s: any(ord(ch) > 127 for ch in str(s)))]
print("All label strings:")
for s in sorted(labels.astype(str)):
    print("  ", repr(s))
print(f"\\nLabels with non-ASCII / replacement characters: {len(bad)}")
for s in bad:
    print("  ", repr(s), "->", [hex(ord(ch)) for ch in s if ord(ch) > 127])
missing_label = int(raw["Label"].isna().sum())
print(f"Rows with missing label: {missing_label}")
"""),
    md("## 8. Audit table"),
    code("""
n_nan_cells = int(X.isna().sum().sum()); n_inf_cells = int(np.isinf(X.to_numpy()).sum())
audit = pd.DataFrame([
    ["Exact duplicate rows", f"{n_exact:,} rows ({100*n_exact/len(raw):.2f} %)",
     "Most dangerous: a random split puts copies in train and test. Remove BEFORE splitting."],
    ["Conflicting duplicates", f"{len(conf_vecs):,} vectors / {int(conf_rows.sum()):,} rows; {n_conf_benign_vs_attack:,} benign-vs-attack",
     "Same input, different labels: label noise or unresolvable flows. Drop all of them."],
    ["NaN values", f"{n_nan_cells:,} cells in {int((X.isna().sum()>0).sum())} columns",
     "Division by zero duration. Impute with a median fitted on train only."],
    ["Infinity values", f"{n_inf_cells:,} cells in {int((np.isinf(X.to_numpy()).sum(axis=0)>0).sum())} columns",
     "Rate features with zero duration. Convert to NaN, then impute (train-fitted)."],
    ["Negative values", f"{int(neg['negative_values'].sum()):,} cells in {len(neg)} columns",
     "Impossible physically; Init_Win_bytes = -1 means 'not observed'. Flag + clip at 0."],
    ["Constant columns", f"{len(constant_cols)}: " + ", ".join(constant_cols),
     "No information. Removed by a VarianceThreshold fitted on train."],
    ["Identical columns", f"{len(ident_groups)} groups, {sum(len(g)-1 for g in ident_groups)} redundant columns",
     "Exact copies (incl. Fwd Header Length.1). Drop copies before deduplication."],
    ["Destination Port", f"{X['Destination Port'].nunique():,} distinct ports",
     "Shortcut feature: attacks in the testbed hit fixed ports. Drop it."],
    ["Broken label strings", f"{len(bad)} labels", "Invalid byte for the dash in web-attack labels. Repair to '-'."],
    ["Class imbalance", f"attacks {100*is_attack.mean():.2f} %; smallest: " +
     ", ".join(f"{k} ({v})" for k, v in raw['Label'].value_counts().tail(3).items()),
     "Use PR-AUC, class weights; rare attacks reported as counts only."],
], columns=["Finding", "Quantity", "Conclusion"])
with pd.option_context("display.max_colwidth", 120):
    display(audit.style.hide(axis="index").set_properties(**{"text-align": "left"})
            .set_table_styles([{"selector": "th", "props": [("text-align", "left")]}]))
(ROOT / "artifacts").mkdir(exist_ok=True)
audit.to_csv(ROOT / "artifacts" / "audit_table.csv", index=False)
issues_by_day.to_csv(ROOT / "artifacts" / "audit_issues_by_day.csv")
issues_by_label.to_csv(ROOT / "artifacts" / "audit_issues_by_label.csv")
""", tag="figA4"),
]

# ======================================================================================
# Notebook 2: Task 2 -- Cleaning and leakage-free splits
# ======================================================================================
nb2 = nbf.v4.new_notebook()
nb2.cells = [
    md("""
# Task 2 — Cleaning and Leakage-Free Splits
DLC Assignment 1 · Person 1 (data). All functions live in `src/prepare_data.py`, which the team imports.

**Order:** columns → labels/values → duplicates → split → preprocessing fitted on train only → overlap check → manifest.
"""),
    code(SETUP),
    code("""
raw = P.load_raw(verbose=False)
n_raw = len(raw)
df = P.drop_label_missing(raw)
del raw                                    # free memory: only the working copy is kept
print(f"Raw rows: {n_raw:,}  | rows without a label removed: {n_raw-len(df):,}")
"""),
    md("""
## Step 1 — Remove redundant columns (before deduplication)
Columns that are exact copies of another column (e.g. `Fwd Header Length.1`) are dropped.

**Decision: `Destination Port` is dropped.** In this testbed several attacks always target the same port
(FTP-Patator → 21, SSH-Patator → 22, web/DoS → 80), so a model can learn the port instead of the traffic
behaviour, which would not transfer to a real network. Columns must be dropped *before* deduplication,
because rows that differed only in a dropped column become new duplicates.
"""),
    code("""
# Why columns go first: count exact duplicates with and without Destination Port
F0 = P.feature_columns(df)
def n_dups(cols):
    k = pd.DataFrame({"h": P.row_hashes(df[cols]).to_numpy(), "lab": df["Label"].to_numpy()})
    return int(k.duplicated().sum())
with_port = n_dups(F0)
without_port = n_dups([c for c in F0 if c != "Destination Port"])
print(f"Exact duplicates WITH Destination Port   : {with_port:>9,}")
print(f"Exact duplicates WITHOUT Destination Port: {without_port:>9,}")
print(f"-> {without_port - with_port:,} rows only become duplicates after the port is dropped.")
print("   If the port were dropped AFTER deduplication, these copies would stay and could land in train and test.")

n_cols_before = len(F0)
df, dropped = P.drop_redundant_columns(df)
print(f"\\nFeature columns: {n_cols_before} -> {len(P.feature_columns(df))}")
""", tag="figA5"),
    md("""
## Step 2 — Repair labels and fix values (stateless, row-wise)
* Broken dash in web-attack labels → `-`.
* `±Inf` → `NaN` (imputed later by the train-fitted pipeline).
* **Decision on negatives:** `Init_Win_bytes_forward/backward = -1` means "window not observed", so a 0/1 flag
  column keeps that information; then every negative value is clipped at 0 because no CICFlowMeter feature can be
  negative. These rules use no statistics of the data, so applying them before the split cannot leak.
"""),
    code("""
before = sorted(map(str, df["Label"].unique()))
df = P.repair_labels(df)
after = sorted(map(str, df["Label"].unique()))
print("Changed labels:")
for a, b in zip(before, after):
    if a != b:
        print(f"   {a!r:<32} -> {b!r}")
feats_tmp = P.feature_columns(df)
neg_before = int((df[feats_tmp] < 0).sum().sum()); inf_before = int(np.isinf(df[feats_tmp].to_numpy()).sum())
df = P.fix_values(df)
F = P.feature_columns(df)
print(f"Negative cells: {neg_before:,} -> {int((df[F] < 0).sum().sum())}")
print(f"Inf cells     : {inf_before:,} -> {int(np.isinf(df[F].to_numpy()).sum())}")
print(f"NaN cells now : {int(df[F].isna().sum().sum()):,} (to be imputed inside the pipeline)")
print("Flag columns added:", [c for c in F if c.endswith('_neg')])
"""),
    md("""
## Step 3 — Remove duplicates BEFORE splitting
* Exact duplicates (same features and label, day ignored): keep the first occurrence.
* **Decision on conflicting duplicates:** drop **all** rows of a feature vector that carries more than one label.
  The label of such a vector is unreliable (labelling error or a flow that cannot be told apart from its features),
  keeping one label would mean guessing, and they are a tiny fraction of the data.
"""),
    code("""
labels_before = df["Label"].value_counts()
df, dd = P.deduplicate(df, verbose=False)
df = df.reset_index(drop=True)
df["y"] = (df["Label"] != "BENIGN").astype("int8")
labels_after = df["Label"].value_counts()

print(f"Rows in raw files                 : {n_raw:>10,}")
print(f"Rows before deduplication         : {dd['rows_before']:>10,}")
print(f"Exact duplicates removed          : {dd['exact_duplicates_removed']:>10,}")
print(f"Conflicting vectors / rows removed: {dd['conflicting_vectors']:>10,} / {dd['conflicting_rows_removed']:,}")
print(f"Rows after deduplication          : {dd['rows_after']:>10,}  ({100*dd['rows_after']/dd['rows_before']:.1f} % kept)")
cmp = pd.DataFrame({"before": labels_before, "after": labels_after}).fillna(0).astype(int)
cmp["removed_%"] = (100 * (1 - cmp["after"] / cmp["before"])).round(1)
display(cmp.sort_values("before", ascending=False))
""", tag="figA6"),
    md("## Step 4 — Stratified 70 / 15 / 15 split (seed fixed)\nStratified by the original attack label, so every split keeps the same class and attack proportions."),
    code("""
print(f"train_test_split(random_state={P.SEED}), stratify = original Label")
splits = P.split(df, seed=P.SEED)
sizes = pd.DataFrame({k: {"rows": len(v), "share_%": round(100*len(v)/len(df), 2),
                          "benign (0)": int((v["y"]==0).sum()), "attack (1)": int((v["y"]==1).sum()),
                          "attack_%": round(100*v["y"].mean(), 3)} for k, v in splits.items()}).T
sizes = sizes.astype({"rows": int, "benign (0)": int, "attack (1)": int})
display(sizes)
per_label_split = pd.DataFrame({k: v["Label"].value_counts() for k, v in splits.items()}).fillna(0).astype(int)
per_label_split["total"] = per_label_split.sum(axis=1)
display(per_label_split.sort_values("total", ascending=False))
""", tag="figA7"),
    md("""
## Step 5 — Preprocessing pipeline: fit on TRAIN only
| Step | Learns from data? |
|---|---|
| `SimpleImputer(median)` | **yes** – medians |
| `log1p` | no – fixed formula |
| `VarianceThreshold(0)` (drop constant features) | **yes** – which columns are constant |
| `StandardScaler` | **yes** – mean and std |

No feature selection based on the label is used.
"""),
    code("""
pre = P.build_preprocessor()
X_train = pre.fit_transform(splits["train"][F])      # fit ONLY on the training set
X_val   = pre.transform(splits["val"][F])            # transform only
X_test  = pre.transform(splits["test"][F])           # transform only
print(pre)
kept = pre.named_steps["drop_const"].get_support()
print(f"\\nInput features                  : {len(F)}")
print(f"Constant on train (removed)     : {[f for f, k in zip(F, kept) if not k]}")
print(f"Features after pipeline         : {X_train.shape[1]}")
print(f"Shapes  train {X_train.shape} | val {X_val.shape} | test {X_test.shape}")
print(f"NaN after pipeline              : {int(np.isnan(X_train).sum() + np.isnan(X_val).sum() + np.isnan(X_test).sum())}")
print(f"Train mean/std (should be ~0/1) : {X_train.mean():.3f} / {X_train.std():.3f}")
print(f"Val   mean/std (close, not exact): {X_val.mean():.3f} / {X_val.std():.3f}")
import joblib
joblib.dump(pre, P.PIPELINE_FILE)
print(f"Fitted pipeline saved to {P.PIPELINE_FILE.relative_to(ROOT)}")
""", tag="figA8"),
    md("## Step 6 — Prove the splits are independent\nEvery feature vector is hashed with `pd.util.hash_pandas_object(X, index=False)`; the sets of hashes are intersected."),
    code("""
ov = P.overlap_check(splits, F)
display(ov)
for k, v in splits.items():
    print(f"{k:<5} rows {len(v):>9,} | unique feature hashes {P.row_hashes(v[F]).nunique():>9,}")
assert ov["shared_feature_vectors"].sum() == 0, "Leakage: a feature vector appears in more than one split"
print("\\nOverlap train/val, train/test, val/test =", " / ".join(map(str, ov["shared_feature_vectors"])), "-> splits are independent")
""", tag="figA9"),
    md("## Step 7 — Save the split manifest and the cached splits\nThe manifest stores, for every kept row, its stable id `<day>:<row number in its file>`, the split, the feature hash and the label."),
    code("""
manifest = P.make_manifest(splits, F)
(ROOT / "artifacts").mkdir(exist_ok=True)
manifest.to_csv(ROOT / "artifacts" / "split_manifest.csv.gz", index=False)
P.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
for k, v in splits.items():
    v.to_parquet(P.PROCESSED_DIR / f"{k}.parquet", index=False)
print(manifest.head())
print(manifest["split"].value_counts())

# Reproducibility check: rebuild the split from scratch and compare row ids
again = P.split_indices(df["Label"].to_numpy(), seed=P.SEED)
same = all(np.array_equal(again[k], splits[k].index.to_numpy()) for k in splits)
print("Re-running the split with the same seed gives identical splits:", same)
"""),
    md("## Decisions in numbers (for the report)\nEvery number below is computed here, nothing is typed by hand."),
    code("""
ps_before, ps_after = int(labels_before.get("PortScan", 0)), int(labels_after.get("PortScan", 0))
n_after_exact_with_port = n_raw - with_port
print("1) Destination Port and order of steps")
print(f"   duplicates with port {with_port:,} | without port {without_port:,} | created by dropping the port {without_port-with_port:,}")
print(f"   PortScan rows: {ps_before:,} -> {ps_after:,} ({100*(1-ps_after/ps_before):.1f} % removed)")

print("2) Conflicting duplicates: ALL copies removed (no label kept)")
print(f"   {dd['conflicting_vectors']:,} feature vectors, {dd['conflicting_rows_removed']:,} rows "
      f"({100*dd['conflicting_rows_removed']/dd['rows_before']:.3f} % of rows)")

print("3) Negative values")
print(f"   {neg_before:,} negative cells; Init_Win_bytes_* flagged ({', '.join(c for c in F if c.endswith('_neg'))}), all clipped at 0")

print("4) Train size")
exp_train = round(0.70 * n_after_exact_with_port)
print(f"   if only exact duplicates WITH the port were removed: {n_after_exact_with_port:,} rows -> train ~{exp_train:,}")
print(f"   actual: {len(df):,} rows after cleaning -> train {len(splits['train']):,}")
print(f"   difference {exp_train-len(splits['train']):,} train rows; PortScan alone lost {ps_before-ps_after:,} rows overall")

print("5) Stratify by original label vs binary label (rare classes per split)")
rare = [l for l, n in labels_after.items() if n < 100]
lab = df["Label"].to_numpy(); yb = df["y"].to_numpy()
by_lab = P.split_indices(lab, P.SEED)
from sklearn.model_selection import train_test_split as tts
pos = np.arange(len(df))
tr, tmp = tts(pos, test_size=0.30, stratify=yb, random_state=P.SEED)
va, te = tts(tmp, test_size=0.50, stratify=yb[tmp], random_state=P.SEED)
by_bin = {"train": tr, "val": va, "test": te}
rows = []
for l in rare:
    r = {"label": l}
    for k in ("train", "val", "test"):
        r[f"{k} (orig)"] = int((lab[by_lab[k]] == l).sum())
        r[f"{k} (binary)"] = int((lab[by_bin[k]] == l).sum())
    rows.append(r)
display(pd.DataFrame(rows).set_index("label"))
print("   Stratifying by the original label fixes the share of every attack type in every split;")
print("   binary stratification only fixes the attack share, so rare attacks are distributed by chance.")
"""),
    md("## For teammates\n```python\nfrom prepare_data import prepare_data\nd = prepare_data()   # X_train, y_train, X_val, ..., label_test, pipeline\n```"),
    code("""
import gc
del df, splits, X_train, X_val, X_test; gc.collect()     # free memory before the reload
d = P.prepare_data()
print("keys:", sorted(k for k in d if not k.startswith("raw_")))
excluded = {"Label", "day", "row_id", "y"}
print("Label/day/row_id/y in X features:", bool(excluded & set(P.feature_columns(d["raw_train"]))))
print("Raw loader for Task 6 (no deduplication): P.load_raw_no_dedup()")
for k in ("train", "val", "test"):
    print(f"{k:<5} X {d['X_'+k].shape}  y attacks {int(d['y_'+k].sum()):>7,}  labels {len(set(d['label_'+k]))}")
"""),
]

for name, nb in [("01_data_audit.ipynb", nb1), ("02_cleaning_and_splits.ipynb", nb2)]:
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, HERE / name)
    print("wrote", name)
