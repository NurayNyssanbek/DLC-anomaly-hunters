# DLC Assignment 1 — Leakage-Free Data Preparation and MLP-Based Intrusion Detection

> Data part (Task 1 + Task 2) — Person 1. Persons 2 and 3 extend this README with their sections
> (baselines, leakage experiment, MLP, evaluation).

## 1. Data
* Dataset: **CIC-IDS2017, `MachineLearningCSV.zip`** from the official page
  <https://www.unb.ca/cic/datasets/ids-2017.html> → "Download this dataset" → `CIC-IDS-2017/CSVs/`.
  Download `MachineLearningCSV.md5` too.
* Verify and unpack (the md5 file lists the archive under its original name `MachineLearningCVE.zip`):
  ```bash
  cd data
  md5sum MachineLearningCSV.zip          # must equal the hash in MachineLearningCSV.md5
  unzip MachineLearningCSV.zip           # creates data/MachineLearningCVE/ with 8 CSV files
  ```
* Expected layout:
  ```
  data/MachineLearningCVE/*.csv     (8 files, NOT committed — see .gitignore)
  data/processed/{train,val,test}.parquet   (created by notebook 02 / prepare_data())
  artifacts/split_manifest.csv.gz   (committed: row id, split, feature hash, label)
  ```
* Another location can be used with `export CICIDS_DIR=/path/to/MachineLearningCVE`.
* The dataset is never uploaded to Moodle or to the repository.

## 2. Run order
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_audit.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_cleaning_and_splits.ipynb
```
or open them in Jupyter and run top to bottom.

Teammates (Tasks 3–6) only need:
```python
import sys; sys.path.insert(0, "src")
from prepare_data import prepare_data
d = prepare_data()     # first call builds the cache from the CSVs, later calls are fast
X_train, y_train, X_val, y_val, X_test, y_test = (d[k] for k in
    ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"))
label_test = d["label_test"]   # original attack names for per-attack recall
```
`d["pipeline"]` is the fitted preprocessing pipeline (also saved as `artifacts/preprocessor.joblib`).
For the naive pipeline of Task 6, use `P.load_raw_no_dedup()` (all raw rows, no cleaning) from the same module.
The archive MD5 is checked by `P.verify_md5()` at the top of notebook 01.

## 3. Seeds
`SEED = 42` (`src/prepare_data.py`). `set_seeds()` fixes Python `random`, NumPy and PyTorch;
scikit-learn receives `random_state=SEED`.

## 4. Data decisions (details in the report)
| Step | Decision |
|---|---|
| Redundant columns | drop every exact copy of another column (incl. `Fwd Header Length.1`) |
| Destination Port | dropped (shortcut feature) |
| Labels | broken dash in web-attack labels repaired to `-` |
| Inf | converted to NaN, imputed by the train-fitted median |
| Negative values | `Init_Win_bytes_*` get a 0/1 `_neg` flag; all negatives clipped at 0 |
| Exact duplicates | removed before splitting |
| Conflicting duplicates | all rows of such feature vectors removed |
| Split | 70/15/15, stratified by original label, seed 42 |
| Preprocessing | median imputation → log1p → drop constant features → StandardScaler, fitted on train only |
| Leakage check | feature-vector hashes: overlap train/val/test = 0/0/0 |

## 5. Hardware and run time (data part)
Run on a MacBook Air (Apple Silicon, 8 CPU cores, no GPU), macOS, Python 3.13 (Anaconda),
pandas 2.2.3, numpy 2.1.3, Jupyter Notebook 7:

| Step | Time |
|---|---|
| `01_data_audit.ipynb` (loading the 8 CSV files alone: ~80 s) | ~3.5 min |
| `02_cleaning_and_splits.ipynb` (incl. cache + manifest) | ~4 min |
| `prepare_data()` from cache | < 1 min |

Archive MD5 checked: `4f83860afbf29cac8163854095bf6cf7`.

## 6. Outputs of the data part
| File | Content |
|---|---|
| `artifacts/audit_table.csv`, `audit_issues_by_day.csv`, `audit_issues_by_label.csv` | audit results (Task 1) |
| `artifacts/preprocessor.joblib` | preprocessing pipeline fitted on train only |
| `artifacts/split_manifest.csv.gz` | row id, split, feature hash, label for all 2,199,160 kept rows |
| `report/person1_sections.tex` / `.md` | Data + Method (data part) + answers to Task 1–2 questions |
| `report/figures/fig_label_distribution_per_day.png` | Fig. 1 of the report |
| `screenshots/Fig_A1 … Fig_A9` | Appendix A evidence for Tasks 1–2 (teammates continue from A10) |

---

## 7. Baselines and leakage experiment (Task 3 + Task 6) — Person 2
Run after notebook 02 (needs the cached splits):
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/03_baselines.ipynb            # Task 3
jupyter nbconvert --to notebook --execute --inplace Part_C/task4_task5_mlp_evaluation.ipynb  # Task 4 (Person 3)
jupyter nbconvert --to notebook --execute --inplace notebooks/05_test_evaluation_all_models.ipynb  # Task 5, all models
jupyter nbconvert --to notebook --execute --inplace notebooks/06_leakage_experiment.ipynb   # Task 6
```
(On Windows use `py -m jupyter ...`.)
* Notebook 05 retrains the Task 4 MLP with the same code (`Part_C/training.py`) and configuration,
  saves the checkpoints to `artifacts/models/`, compares the seeds on validation, chooses one threshold
  per model on validation and evaluates LogReg, HistGradientBoosting and the MLP **once** on the test set.
  It writes `artifacts/test_metrics.csv`, `test_recall_per_attack.csv`, `test_soc_cost_summary.csv`.
* `src/evaluation.py` — shared metrics for all models: `pr_auc`, `choose_threshold`
  (team rule: maximum F1 on validation), `compute_metrics` (PR-AUC, ROC-AUC, F1, precision,
  recall, FPR, accuracy), `time_inference` (seconds per 10,000 flows).
* Notebook 03 never touches the test set. It saves `artifacts/models/{LogisticRegression,HistGradientBoosting}.joblib`
  (not committed, rebuilt by the notebook), `baseline_tuning_*.csv`, `baseline_best_params.json`, `baseline_costs.csv`.
* Notebook 06 needs `artifacts/test_metrics.csv` from Task 5 with a `model` column and the
  `compute_metrics` keys as columns (row `HistGradientBoosting` is used as the clean result).
* Screenshots: Fig. A10–A11 (Task 3), Fig. A17–A19 (Task 5), Fig. A20–A22 (Task 6).

| Step | Time on our hardware |
|---|---|
| `03_baselines.ipynb` | _fill in after the run_ |
| `05_test_evaluation_all_models.ipynb` (incl. 3 MLP trainings) | _fill in after the run_ |
| `06_leakage_experiment.ipynb` | _fill in after the run_ |
