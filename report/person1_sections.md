# Report sections — Person 1 (Data: Task 1 + Task 2)

> Paste into the IEEE template (LaTeX version: `person1_sections.tex`). Every number below comes from
> `notebooks/01_data_audit.ipynb` and `notebooks/02_cleaning_and_splits.ipynb` (seed 42) and is backed by
> screenshots Fig. A1–A9 in Appendix A. Figures/tables in the main text: Fig. 1, Table I, Table II.

---

## III. Data

### A. Dataset
We use the `MachineLearningCSV.zip` archive of CIC-IDS2017 [1], verified with the published MD5 hash
(`4f83860afbf29cac8163854095bf6cf7`). It holds eight CSV files, one per capture session (Monday to Friday),
with 2,830,743 flows, 78 CICFlowMeter features and a `Label` column. The task is binary: BENIGN = 0 and
every attack label = 1; the original label is kept for per-attack analysis. Numeric columns are read as
`float32` (0.98 GB in memory). Attacks make up 19.70 % of the raw rows, but the class sizes differ by
five orders of magnitude: BENIGN has 2,273,097 flows, while Infiltration, SQL Injection and Heartbleed have
only 36, 21 and 11 (Fig. 1, Fig. A1). Monday contains benign traffic only.

*Fig. 1. Benign and attack flows per capture session (log scale). File: `report/figures/fig_label_distribution_per_day.png`.*

### B. Audit
The audit only describes the data; no feature is selected by its relation to the label. Table I summarises
the findings; Fig. A3 breaks them down per day and per label.

**Table I. Audit of the raw CIC-IDS2017 data**

| Finding | Quantity | Conclusion |
|---|---|---|
| Exact duplicate rows (features + label) | 331,200 rows (11.70 %); 45,916 groups span >1 day | Most dangerous: a random split puts copies in train and test. Remove before splitting. |
| Conflicting duplicates | 719 feature vectors / 7,144 rows (0.25 %), all BENIGN vs attack | Same input, different labels: label noise or indistinguishable flows. Drop. |
| NaN | 1,358 cells, only in `Flow Bytes/s` | Division by zero duration. Impute with a train-fitted median. |
| Infinity | 4,376 cells in `Flow Bytes/s` and `Flow Packets/s` | Same cause. Convert to NaN, then impute. |
| Negative values | 2,446,321 cells in 13 columns | `Init_Win_bytes_*` = −1 in 51 % / 35 % of rows means "not observed"; the rest (durations, IATs, header lengths down to −3.2·10¹⁰) are extractor errors. Flag + clip at 0. |
| Constant columns | 8 (`Bwd PSH Flags`, `Bwd URG Flags`, six `*Bulk*` columns) | No information. |
| Identical columns | 8 groups, 14 redundant columns (e.g. `Fwd Header Length.1`, `Subflow Fwd Packets` = `Total Fwd Packets`) | Exact copies. Drop before deduplication. |
| Destination Port | 53,805 distinct values | Shortcut feature: attacks in the testbed target fixed ports. Drop. |
| Broken label strings | 3 web-attack labels (`Web Attack \uFFFD Brute Force` …) | Invalid byte for the dash. Repair to "-". |
| Class imbalance | 19.70 % attacks; 3 classes with < 40 flows | Use PR-AUC and class weights; report rare attacks as counts only. |

Duplicates are not spread evenly: they are 28.6 % of the PortScan session, 16.8 % of Thursday afternoon
and 14.2 % of Wednesday, but only 3.7 % of the DDoS session. Per label, 45 % of SSH-Patator, 43 % of
PortScan and 25 % of DoS Hulk and FTP-Patator rows are copies (Fig. A3). Of the conflicting rows, 5,317 are
labelled DoS Hulk, which agrees with the labelling problems reported by Engelen et al. [2].

---

## IV. Method (data part)

### A. Cleaning
The steps are applied in this order, which matters for leakage (Section IV-C):

1. **Columns.** We drop the 14 columns that are exact copies of another column (keeping the first of each
   group) and `Destination Port`, leaving 63 features. Port is removed because several attacks in this
   testbed always hit the same port (FTP-Patator → 21, SSH-Patator → 22, web and DoS → 80), so a model could
   learn the port instead of the flow behaviour, which would not transfer to a real network (Fig. A5).
2. **Labels and values.** The broken dash in the three web-attack labels is replaced with "-". ±Inf becomes
   NaN. For `Init_Win_bytes_forward/backward` we add a 0/1 flag column (`*_neg`) because −1 carries meaning
   ("window not observed"); then every negative value is clipped at 0, since no CICFlowMeter feature can be
   negative. These rules are fixed and use no statistics of the data, so applying them before the split
   cannot leak information. This gives 65 features.
3. **Duplicates.** We remove 630,961 exact duplicates (same features and label, day ignored, first
   occurrence kept) and then all 622 rows of the 311 feature vectors that still carry two labels. We drop
   conflicting vectors entirely instead of keeping one label: their label is unreliable, choosing one would
   be a guess, and they are only 0.022 % of the rows. 2,199,160 rows (77.7 %) remain (Fig. A6).

Deduplication changes the class profile (Fig. A6): PortScan shrinks from 158,930 to 1,851 flows (−98.8 %)
because, once the port is removed, the probes of the scanner are identical; SSH-Patator loses 45 %, DoS Hulk
and FTP-Patator 25 % and BENIGN 18 %. The remaining attack share is 15.29 %.

### B. Splits and preprocessing
The cleaned data are split 70/15/15 into train (1,539,412 rows), validation (329,874) and test (329,874),
stratified by the original attack label with seed 42, so all three splits have 15.287 % attacks and every
attack class appears in each split (Table II, Fig. A7). Heartbleed, SQL Injection and Infiltration have only
2, 3 and 6 test flows.

All data-dependent preprocessing is a scikit-learn `Pipeline` fitted on the training set only and then
applied unchanged to validation and test (Fig. A8): median imputation (learns medians) → `log1p` (fixed
formula, compresses heavy-tailed counts and rates) → `VarianceThreshold(0)` (learns which features are
constant; removes `Bwd PSH Flags`) → `StandardScaler` (learns mean and standard deviation). The output
has 64 features and no NaN; the training set has mean 0.000 and standard deviation 1.000, the validation set
1.002, as expected for statistics learned elsewhere. No label-based feature selection is used.

**Table II. Split sizes**

| Split | Rows | Benign | Attack | Attack % |
|---|---|---|---|---|
| Train | 1,539,412 | 1,304,087 | 235,325 | 15.29 |
| Validation | 329,874 | 279,447 | 50,427 | 15.29 |
| Test | 329,874 | 279,447 | 50,427 | 15.29 |

**Why train has 1.54 M rows and not ~1.75 M.** If only the exact duplicates of the raw data (with the port)
were removed, 2,499,543 rows would remain and train would hold ~1,749,680 rows. Because the port is dropped
*before* deduplication, 299,758 more rows become duplicates, mostly PortScan probes (158,930 → 1,851 rows).
After conflicts are removed, 2,199,160 rows remain and train holds 1,539,412. The smaller set is the correct
one: the extra ~210 k rows would be copies that inflate the evaluation.

**Why stratify by the original label and not by the binary label.** Binary stratification fixes only the
overall attack share; rare attacks are then spread by chance. With the same seed, a binary-stratified split
puts **0 Heartbleed flows in test** (7/4/0 for train/val/test), while stratifying by the original label
gives 8/1/2 and keeps every attack type in every split in the same proportion (computed in notebook 02,
"Decisions in numbers"). This matters for the per-attack recall in Task 5.

The fitted pipeline is saved as `artifacts/preprocessor.joblib`; `prepare_data()` returns it together with
`X_*`, `y_*` and the original labels, and `load_raw_no_dedup()` gives the raw rows for the leakage experiment
(Task 6). The archive MD5 is checked inside notebook 01.

### C. Leakage checks
Each feature vector is hashed with `pd.util.hash_pandas_object(X, index=False)`. The number of hashes shared
by train/validation, train/test and validation/test is **0 / 0 / 0**, and every split contains only unique
vectors (Fig. A9). A split manifest (`artifacts/split_manifest.csv.gz`) stores for each of the 2,199,160
kept rows its stable id (`<day>:<row in file>`), split, feature hash and label; re-running the split with the
same seed reproduces it exactly. The team uses one module, `src/prepare_data.py`, so the baselines, the MLP
and the evaluation all see identical splits and preprocessing.

---

## Answers to the Task 1 and Task 2 questions

**Which problem found in the audit is the most dangerous for model evaluation, and why?**
Exact duplicates. 331,200 rows (11.7 %) repeat another row, and 45,916 duplicate groups even span different
days. With a random split, copies of the same flow end up in both training and test sets, so the model is
tested partly on rows it has memorised. This inflates every metric and hides how the detector behaves on
unseen traffic. The other problems (NaN, constants, broken labels) break or slow down training, but they do
not make the evaluation dishonest.

**Why does the dataset contain a day with benign traffic only, and why is that day useful?**
Monday was recorded before any attack was launched, to capture normal network activity of the testbed. It
provides 529,918 flows that are benign with high confidence: a clean reference of normal behaviour, a large
source of negative examples that is not contaminated by attack-time labelling errors, a way to measure the
false-alarm rate on known-clean traffic, and a training set for anomaly detectors that learn only normal
behaviour.

**Why must duplicates be removed before splitting and not after?**
Removing duplicates inside each split after splitting does not remove copies that already sit on both sides
of the split: one copy stays in train and another in test. Only deduplication of the whole dataset before
the split guarantees that each feature vector exists once and can therefore be in only one split. Our hash
check confirms the result: 0 shared vectors between any two splits.

**Why must column removal come before deduplication? What happens if you drop Destination Port after deduplicating?**
Rows that differ only in a dropped column become identical once it is removed. In our data, 331,200 rows
are duplicates with the port, but 630,958 without it (Fig. A5): 299,758 rows, mostly PortScan
probes to different ports, become duplicates only after the port is dropped. If the port were removed after
deduplication, these new copies would stay in the data and could be split across train and test, which is
exactly the leakage that deduplication is meant to prevent.

**Which of your preprocessing steps learn from the data, and which do not? Why does the difference matter?**
Learning steps: median imputation (medians), constant-feature removal (which columns are constant) and
standardisation (means and standard deviations). Non-learning steps: dropping redundant columns and the
port, label repair, Inf → NaN, negative-value flags and clipping, `log1p`, and deduplication. Steps that
learn statistics must be fitted on the training set only; if they saw validation or test data, information
about those sets would enter the model and the evaluation would no longer be independent. Fixed rules can
be applied to all data before the split because they compute nothing from other rows.

---

## References (add to the report's list)
[1] I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and
Intrusion Traffic Characterization," in *Proc. ICISSP*, 2018, pp. 108–116, doi:10.5220/0006639801080116.
[2] G. Engelen, V. Rimmer, W. Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case
Study," in *Proc. IEEE SPW*, 2021, pp. 7–12, doi:10.1109/SPW53761.2021.00009.
[3] D. Arp et al., "Dos and Don'ts of Machine Learning in Computer Security," in *Proc. USENIX Security*,
2022, pp. 3971–3988.

## Appendix A captions (Person 1)
- Fig. A1. Task 1: label distribution per day.
- Fig. A2. Task 1: counting exact duplicates and conflicting labels.
- Fig. A3. Task 1: data problems per day and per attack label.
- Fig. A4. Task 1: final audit table.
- Fig. A5. Task 2: redundant columns removed and effect of Destination Port on duplicates.
- Fig. A6. Task 2: row counts before and after deduplication.
- Fig. A7. Task 2: split sizes and label counts per split.
- Fig. A8. Task 2: preprocessing pipeline fitted on train, applied to validation and test.
- Fig. A9. Task 2: overlap check between splits (0 / 0 / 0).
- (Teammates continue from Fig. A10.)
