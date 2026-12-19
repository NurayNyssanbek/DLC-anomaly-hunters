"""
prepare_data.py -- data loading, cleaning and leakage-free splits for CIC-IDS2017.

Owner: Person 1 (Task 1 + Task 2), DLC Assignment 1.

Teammates use it like this:

    from prepare_data import prepare_data
    d = prepare_data()                     # dict
    X_train, y_train = d["X_train"], d["y_train"]
    X_val,   y_val   = d["X_val"],   d["y_val"]
    X_test,  y_test  = d["X_test"],  d["y_test"]
    label_test = d["label_test"]           # original attack name, for per-attack recall

The first call builds everything from the raw CSVs (a few minutes) and caches the
cleaned splits in data/processed/. Later calls read the cache (seconds).

Order of operations (it matters, see report):
    1. load 8 CSVs, strip column names, add `day`, numeric columns as float32
    2. drop columns that duplicate another column  (+ Destination Port)
    3. repair broken label strings
    4. Inf -> NaN, negative values: flag + clip at 0       (stateless, row-wise)
    5. drop exact duplicate rows                           (BEFORE the split)
    6. drop conflicting duplicates (same features, different labels)
    7. stratified 70/15/15 split with a fixed seed
    8. preprocessing Pipeline fitted on TRAIN ONLY:
         median imputation -> log1p -> drop constant features -> StandardScaler
    9. hash check: no feature vector appears in more than one split (0/0/0)
   10. save a split manifest so anyone can rebuild the same splits
"""
from __future__ import annotations

import glob
import hashlib
import joblib
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
SEED = 42

ROOT = Path(__file__).resolve().parents[1]           # project root
DATA_DIR = ROOT / "data"
# folder created by unzipping the archive; can be overridden with the CICIDS_DIR env variable
RAW_DIR = Path(os.environ.get("CICIDS_DIR", DATA_DIR / "MachineLearningCVE"))
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"

# file name -> short day tag (one capture session per file)
DAY_OF_FILE = {
    "Monday-WorkingHours.pcap_ISCX.csv": "Mon",
    "Tuesday-WorkingHours.pcap_ISCX.csv": "Tue",
    "Wednesday-workingHours.pcap_ISCX.csv": "Wed",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "Thu-AM",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": "Thu-PM",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": "Fri-AM",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "Fri-PM-PortScan",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "Fri-PM-DDoS",
}
DAY_ORDER = list(DAY_OF_FILE.values())

LABEL_COL = "Label"
DAY_COL = "day"
ROW_ID_COL = "row_id"          # "<day>:<row number inside its file>", stable id of a raw row

# Decision (Task 2, step 1): Destination Port is removed. Several attacks in this testbed
# always hit the same port, so a model could learn the port instead of the behaviour.
DROP_DESTINATION_PORT = True

# Columns whose negative values carry meaning (-1 = "TCP window not observed"):
# we keep that information in a 0/1 flag before clipping.
NEG_FLAG_COLS = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]


ARCHIVE = DATA_DIR / "MachineLearningCSV.zip"
ARCHIVE_MD5 = DATA_DIR / "MachineLearningCSV.md5"
PIPELINE_FILE = ARTIFACTS_DIR / "preprocessor.joblib"


def verify_md5(archive: Path = ARCHIVE, md5_file: Path = ARCHIVE_MD5) -> tuple[str, str, bool]:
    """Compare the MD5 of the downloaded archive with the official .md5 file.
    (The official file lists the archive under its original name MachineLearningCVE.zip.)"""
    h = hashlib.md5()
    with open(archive, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    expected = Path(md5_file).read_text().split()[0].strip().lower()
    actual = h.hexdigest()
    return expected, actual, expected == actual


def set_seeds(seed: int = SEED) -> None:
    """Fix Python, NumPy (and PyTorch if installed) random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------------------
# 1. Loading
# --------------------------------------------------------------------------------------
def list_csv_files(raw_dir: Path = RAW_DIR) -> list[Path]:
    files = sorted(Path(p) for p in glob.glob(str(raw_dir / "*.csv")))
    missing = set(DAY_OF_FILE) - {f.name for f in files}
    if missing:
        raise FileNotFoundError(f"Missing CSV files in {raw_dir}: {sorted(missing)}")
    # keep the chronological order of DAY_OF_FILE
    order = {name: i for i, name in enumerate(DAY_OF_FILE)}
    return sorted([f for f in files if f.name in order], key=lambda f: order[f.name])


def _read_one(path: Path) -> pd.DataFrame:
    """Read one CSV: numeric columns as float32, Label as text.

    Label strings are decoded as UTF-8 with errors='replace', so any byte that is not
    valid UTF-8 shows up as U+FFFD and can be counted in the audit.
    """
    header = pd.read_csv(path, nrows=0, encoding="utf-8", encoding_errors="replace")
    raw_cols = list(header.columns)                   # may contain leading spaces
    dtypes = {c: "float32" for c in raw_cols if c.strip() != LABEL_COL}
    df = pd.read_csv(
        path,
        dtype=dtypes,
        encoding="utf-8",
        encoding_errors="replace",
        na_values=["NaN", "nan", ""],
        keep_default_na=True,
        low_memory=False,
    )
    df.columns = [c.strip() for c in df.columns]      # strip leading/trailing spaces
    return df


def load_raw(raw_dir: Path = RAW_DIR, verbose: bool = True) -> pd.DataFrame:
    """Load and concatenate all eight files. Adds `day` and `row_id`. No cleaning."""
    parts = []
    for path in list_csv_files(raw_dir):
        df = _read_one(path)
        day = DAY_OF_FILE[path.name]
        df[DAY_COL] = day
        df[ROW_ID_COL] = day + ":" + pd.RangeIndex(len(df)).astype(str)
        parts.append(df)
        if verbose:
            print(f"{path.name:<62} {len(df):>9,} rows")
    out = pd.concat(parts, ignore_index=True)
    out[DAY_COL] = pd.Categorical(out[DAY_COL], categories=DAY_ORDER, ordered=True)
    return out


def load_raw_no_dedup(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """For the leakage experiment (Task 6): all raw rows, duplicates and conflicts kept.
    Only column names are stripped and `day`/`row_id` added; nothing else is changed."""
    return load_raw(raw_dir, verbose=False)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All columns except label, day and row id."""
    return [c for c in df.columns if c not in (LABEL_COL, DAY_COL, ROW_ID_COL, "y")]


# --------------------------------------------------------------------------------------
# Hashing helpers (used by the audit, deduplication and the overlap check)
# --------------------------------------------------------------------------------------
def row_hashes(X: pd.DataFrame) -> pd.Series:
    """64-bit hash of each row's values (index ignored)."""
    return pd.util.hash_pandas_object(X, index=False)


def identical_column_groups(df: pd.DataFrame, cols: list[str]) -> list[list[str]]:
    """Groups of columns whose values are identical in every row."""
    digest_to_cols: dict[str, list[str]] = {}
    for c in cols:
        v = df[c].to_numpy()
        h = hashlib.md5(np.ascontiguousarray(v).tobytes()).hexdigest()
        digest_to_cols.setdefault(h, []).append(c)
    groups = []
    for group in digest_to_cols.values():
        if len(group) > 1:
            # confirm (hash collisions are practically impossible, but cheap to verify)
            base = df[group[0]]
            same = [group[0]] + [c for c in group[1:] if base.equals(df[c])]
            if len(same) > 1:
                groups.append(same)
    return groups


# --------------------------------------------------------------------------------------
# 2-6. Cleaning (all steps here are rule-based; none of them learns statistics
#      that could leak from validation/test into training)
# --------------------------------------------------------------------------------------
def drop_redundant_columns(df: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Drop every column that is an exact copy of an earlier column, plus Destination Port."""
    feats = feature_columns(df)
    to_drop = []
    for group in identical_column_groups(df, feats):
        to_drop += group[1:]                          # keep the first, drop the copies
    if "Fwd Header Length.1" in df.columns and "Fwd Header Length.1" not in to_drop:
        to_drop.append("Fwd Header Length.1")
    if DROP_DESTINATION_PORT and "Destination Port" in df.columns:
        to_drop.append("Destination Port")
    if verbose:
        print(f"Dropping {len(to_drop)} columns: {to_drop}")
    return df.drop(columns=to_drop), to_drop


def repair_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the broken dash in 'Web Attack ? Brute Force' etc. and normalise whitespace."""
    lab = df[LABEL_COL].astype(str)
    lab = lab.str.replace("�", "-", regex=False)       # replacement char from bad bytes
    lab = lab.str.replace("\x96", "-", regex=False)         # raw cp1252 en dash, if read as latin-1
    lab = lab.str.replace("–", "-", regex=False)       # proper en dash
    lab = lab.str.replace(r"\s+", " ", regex=True).str.strip()
    df[LABEL_COL] = lab
    return df


def fix_values(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise, stateless value fixes (safe to apply before the split):
       * +/-Inf -> NaN (NaN is imputed later, inside the train-fitted pipeline)
       * Init_Win_bytes_*: add a 0/1 flag '<col>_neg' (value was negative, i.e. -1 'unknown')
       * every negative value is clipped at 0 (all CICFlowMeter features are counts,
         sizes, durations, rates or flags, so they cannot be negative physically)
    """
    feats = feature_columns(df)
    for c in NEG_FLAG_COLS:
        if c in df.columns:
            df[c + "_neg"] = (df[c] < 0).astype("float32")
    for c in feats:                              # column by column: no full-table copies
        v = df[c].to_numpy(dtype="float32", copy=True)
        v[np.isinf(v)] = np.nan
        np.clip(v, 0, None, out=v)               # NaN stays NaN
        df[c] = v
    return df


def drop_label_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Rows without a label (empty trailing lines in some files) cannot be used."""
    bad = df[LABEL_COL].isna() | (df[LABEL_COL].astype(str).str.strip().isin(["", "nan"]))
    return df.loc[~bad]


def deduplicate(df: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Remove exact duplicates (features + label, ignoring day/row_id), then remove ALL rows
    of feature vectors that carry more than one label (conflicting duplicates)."""
    feats = feature_columns(df)
    stats = {"rows_before": len(df)}

    h = row_hashes(df[feats])                                   # hash of features only
    key = pd.DataFrame({"h": h.to_numpy(), "lab": df[LABEL_COL].to_numpy()}, index=df.index)

    # exact duplicates: same feature hash and same label -> keep first occurrence
    exact_dup = key.duplicated(keep="first")
    stats["exact_duplicates_removed"] = int(exact_dup.sum())
    df = df.loc[~exact_dup]
    key = key.loc[~exact_dup]

    # conflicting duplicates: same feature hash, >1 distinct label -> drop all of them
    n_lab = key.groupby("h")["lab"].transform("nunique")
    conflict = n_lab > 1
    stats["conflicting_vectors"] = int(key.loc[conflict, "h"].nunique())
    stats["conflicting_rows_removed"] = int(conflict.sum())
    df = df.loc[~conflict.to_numpy()]
    stats["rows_after"] = len(df)
    if verbose:
        for k, v in stats.items():
            print(f"{k:<28} {v:>10,}")
    return df, stats


def clean(df_raw: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Full cleaning in the required order: columns -> labels/values -> duplicates."""
    info = {}
    df = drop_label_missing(df_raw)
    info["rows_without_label_removed"] = len(df_raw) - len(df)
    df, info["dropped_columns"] = drop_redundant_columns(df, verbose)
    df = repair_labels(df)
    df = fix_values(df)
    df, dedup_stats = deduplicate(df, verbose)
    info.update(dedup_stats)
    df = df.reset_index(drop=True)
    df["y"] = (df[LABEL_COL] != "BENIGN").astype("int8")    # BENIGN = 0, any attack = 1
    return df, info


# --------------------------------------------------------------------------------------
# 7. Split
# --------------------------------------------------------------------------------------
def split(df: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Stratified 70/15/15 split. Stratified by the ORIGINAL attack label, which also keeps
    the binary label balanced and spreads the rare attacks over all three splits."""
    idx = split_indices(df[LABEL_COL].to_numpy(), seed)
    return {k: df.iloc[v] for k, v in idx.items()}


def split_indices(labels: np.ndarray, seed: int = SEED) -> dict[str, np.ndarray]:
    """Positions of the rows in each split (cheap: splits an index array, not the data)."""
    pos = np.arange(len(labels))
    tr, tmp = train_test_split(pos, test_size=0.30, stratify=labels, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=labels[tmp], random_state=seed)
    return {"train": np.sort(tr), "val": np.sort(va), "test": np.sort(te)}


# --------------------------------------------------------------------------------------
# 8. Preprocessing pipeline (data-dependent steps -> fit on train only)
# --------------------------------------------------------------------------------------
def build_preprocessor() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),                    # learns medians
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),  # fixed formula
        ("drop_const", VarianceThreshold(threshold=0.0)),                # learns which are constant
        ("scale", StandardScaler()),                                     # learns mean/std
    ])


# --------------------------------------------------------------------------------------
# 9. Overlap check
# --------------------------------------------------------------------------------------
def overlap_check(splits: dict[str, pd.DataFrame], feats: list[str]) -> pd.DataFrame:
    hs = {k: set(row_hashes(v[feats]).to_numpy().tolist()) for k, v in splits.items()}
    rows = []
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        rows.append({"pair": f"{a} ∩ {b}", "shared_feature_vectors": len(hs[a] & hs[b])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 10. Manifest
# --------------------------------------------------------------------------------------
def make_manifest(splits: dict[str, pd.DataFrame], feats: list[str]) -> pd.DataFrame:
    parts = []
    for name, d in splits.items():
        parts.append(pd.DataFrame({
            ROW_ID_COL: d[ROW_ID_COL].to_numpy(),
            "split": name,
            "feature_hash": row_hashes(d[feats]).to_numpy().astype("uint64").astype(str),
            "label": d[LABEL_COL].to_numpy(),
        }))
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------------------
# Public entry point for the team
# --------------------------------------------------------------------------------------
def build_and_cache(raw_dir: Path = RAW_DIR, verbose: bool = True) -> dict:
    """Run the whole data preparation once and write cache + manifest."""
    set_seeds()
    raw = load_raw(raw_dir, verbose)
    df, info = clean(raw, verbose)
    del raw
    splits = split(df)
    feats = feature_columns(df)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        d.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)
    make_manifest(splits, feats).to_csv(ARTIFACTS_DIR / "split_manifest.csv.gz", index=False)
    joblib.dump(build_preprocessor().fit(splits["train"][feats]), PIPELINE_FILE)
    return info


def prepare_data(rebuild: bool = False, verbose: bool = False) -> dict:
    """Return leakage-free, preprocessed splits.

    Keys: X_train, X_val, X_test (float32 numpy), y_train, y_val, y_test (int8 numpy),
          label_train, label_val, label_test (original attack label strings),
          pipeline (sklearn Pipeline fitted on train only; also under key "preprocessor"),
          feature_names (after the pipeline),
          raw_train, raw_val, raw_test (cleaned but untransformed DataFrames).
    X never contains Label, day, row_id or y.
    """
    set_seeds()
    if rebuild or not (PROCESSED_DIR / "train.parquet").exists():
        build_and_cache(verbose=verbose)
    sp = {k: pd.read_parquet(PROCESSED_DIR / f"{k}.parquet") for k in ("train", "val", "test")}
    feats = feature_columns(sp["train"])
    assert not set(feats) & {LABEL_COL, DAY_COL, ROW_ID_COL, "y"}
    if PIPELINE_FILE.exists() and not rebuild:
        pipe = joblib.load(PIPELINE_FILE)                         # already fitted on train
    else:
        pipe = build_preprocessor().fit(sp["train"][feats])       # fit on TRAIN only
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, PIPELINE_FILE)
    out = {
        "X_train": pipe.transform(sp["train"][feats]).astype("float32"),
        "X_val": pipe.transform(sp["val"][feats]).astype("float32"),
        "X_test": pipe.transform(sp["test"][feats]).astype("float32"),
        "pipeline": pipe,
        "preprocessor": pipe,
        "feature_names": list(pipe.get_feature_names_out(feats)),
    }
    for k, d in sp.items():
        out[f"y_{k}"] = d["y"].to_numpy()
        out[f"label_{k}"] = d[LABEL_COL].to_numpy()
        out[f"raw_{k}"] = d
    return out


if __name__ == "__main__":
    d = prepare_data(verbose=True)
    for k in ("train", "val", "test"):
        print(k, d[f"X_{k}"].shape, "attacks:", int(d[f"y_{k}"].sum()))
