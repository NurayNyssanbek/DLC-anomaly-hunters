# Report sections — Person 3 (MLP: Task 4 + Task 5)

> Paste into the IEEE template (LaTeX version: `person3_sections.tex`), after Person 1's Data/Method
> sections and Person 2's Baselines subsection. All test-set numbers below come from the team's shared
> evaluation notebook, `notebooks/05_test_evaluation_all_models.ipynb` (`artifacts/test_metrics.csv`,
> `test_recall_per_attack.csv`, `test_soc_cost_summary.csv`), not from the author's standalone
> `Part_C/task4_task5_mlp_evaluation.ipynb` run — the two were trained with identical code and seeds but
> on different hardware, so their absolute numbers differ slightly (see note in IV-E). Figures/tables
> continue Person 1's numbering: Table III, Table IV, Fig. 2, Fig. 3. Evidence: screenshots Fig. A12–A19.

---

## IV. Method (continued)

### E. MLP architecture and training (Task 4)

The neural detector (`MLPClassifier`, `Part_C/mlp_model.py`) is a fully connected network with two hidden
layers (128 and 64 units), ReLU activations and dropout (p = 0.3) after each hidden layer, ending in a
single output logit (Fig. A12). Using a raw logit with `nn.BCEWithLogitsLoss` rather than a sigmoid followed
by `BCELoss` is more numerically stable. The model has **16,641 trainable parameters**.

Class imbalance (train set: 235,325 / 1,539,412 ≈ 15.29 % attacks) is handled with
`pos_weight = n_negative / n_positive = 1,304,087 / 235,325 ≈ 5.54` in `BCEWithLogitsLoss`, computed from the
**training split only**. This makes a missed attack cost the loss roughly 5.5 times more than a false alarm,
without altering the data itself (unlike oversampling), and avoids leaking validation/test information into
the loss.

The model is optimised with Adam (lr = 1 × 10⁻³, weight decay = 1 × 10⁻⁴), batch size 1024
(`Part_C/training.py`). Training stops early when validation PR-AUC has not improved by at least 10⁻⁴ for 10
consecutive epochs (Fig. A13–A14), and the restored checkpoint is the one with the best validation PR-AUC,
never the last epoch's weights — this is what "early stopping on the validation set" means operationally
(Task 4, question 2, answered below). All sources of randomness (Python `random`, NumPy, PyTorch CPU/CUDA)
are fixed per run via `set_seed()`.

Fig. 2 shows training/validation BCE loss and validation PR-AUC per epoch for one representative run.
Training loss falls from ≈0.094 to ≈0.025; validation loss tracks consistently below training loss and
flattens near 0.019–0.020, with no sign of overfitting. Validation PR-AUC rises sharply in the first 2–3
epochs (0.9985 → >0.9993) and then plateaus around 0.9994–0.9996 until early stopping, typically between
epoch 18 and 20.

*Fig. 2. Training/validation loss and validation PR-AUC per epoch (best seed). File:
`Part_C/learning_curves.png`.*

To check training stability, the configuration was trained independently with **three random seeds** on the
author's own hardware (Fig. A16):

**Table III. MLP training stability across seeds (author's hardware)**

| Seed | Best epoch | Val PR-AUC | Test PR-AUC | Train time (s) | Inference / 10k flows (ms) |
|---|---|---|---|---|---|
| 0 | 8 | 0.9995 | 0.9994 | 542.8 | 2.11 |
| 1 | 10 | 0.9995 | 0.9995 | 596.2 | 2.05 |
| 2 | 10 | 0.9995 | 0.9995 | 594.8 | 2.05 |

Test PR-AUC: **mean = 0.9995, std ≈ 0.0001** across seeds — convergence does not depend meaningfully on
weight initialisation or batch order (Task 4, question 3, answered below).

**Note on two evaluation runs.** The configuration above was later retrained with the same code and seeds
inside the team's shared evaluation notebook (`notebooks/05_test_evaluation_all_models.ipynb`), which also
trains the Logistic Regression and HistGradientBoosting baselines and performs the single, official test-set
evaluation for Task 5. That run reports a training time of 1,062.8 s for the selected MLP checkpoint — higher
than the author's own-hardware figures above because it ran on different hardware, not because the model or
data changed. All Results numbers in Section V use the **official, committed** run
(`artifacts/test_metrics.csv`), so that every number in the report matches a screenshot and the notebook
output exactly, as the assignment requires.

---

## V. Results (Task 5)

### A. Threshold selection and test-set comparison

One decision threshold per model was chosen on the **validation set** by the maximum-F1 rule and applied,
unchanged, to the test set exactly once (Fig. A17): 0.76 for Logistic Regression, 0.845 for
HistGradientBoosting, 0.79 for the MLP.

**Table IV. Test-set metrics, all three models (one evaluation each)**

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | FPR | Train time (s) | Inference / 10k flows (s) |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9763 | 0.9957 | 0.9349 | 0.9283 | 0.9417 | 0.01313 | 155.0 | 0.00202 |
| **HistGradientBoosting** | **0.9999** | **0.9999887** | **0.9972** | **0.9980** | **0.9965** | **0.00037** | 153.4 | 0.14818 |
| MLP | 0.9995 | 0.9999 | 0.9931 | 0.9946 | 0.9916 | 0.00097 | 1062.8 | 0.01018 |

By PR-AUC — the assignment's primary metric — **HistGradientBoosting is the best model** on this test set,
ahead of the MLP (0.99994 vs 0.99945) and well ahead of Logistic Regression (0.9763). Its confusion matrix
(Fig. 3, Fig. A18) is TN = 279,345, FP = 102, FN = 176, TP = 50,251.

*Fig. 3. HistGradientBoosting confusion matrix, test set, threshold = 0.845. File:
`report/figures/fig_confusion_matrix_best_model.png`.*

### B. Is the MLP worth its computational cost?

No, not on this dataset. HistGradientBoosting matches or beats the MLP on every test-set metric
(PR-AUC, F1, precision, recall, FPR) while training in 153 s versus 1,063 s for the MLP — roughly 7 times
faster. The MLP's only practical advantage is per-flow inference latency: 0.0102 s per 10,000 flows versus
0.148 s for HistGradientBoosting, i.e. the tree ensemble is about **73× slower at inference** than the fastest
model (Logistic Regression) and about **14.5× slower than the MLP** (`test_soc_cost_summary.csv`). In an
offline evaluation like this one, that difference is invisible; in a SOC that must score flows close to
real time, it could matter more than the small PR-AUC gap, which is the honest trade-off to report rather
than a simple "MLP loses."

### C. Per-attack recall and error analysis (best model: HistGradientBoosting)

Aggregate recall (99.65 %) hides weaker spots (Fig. A19, `test_recall_per_attack.csv`): **Bot** recall is only
61.4 % (129/210), well below every other class; the next-weakest are **Web Attack – Brute Force** at 95.0 %
(209/220) and **Web Attack – XSS** at 91.8 % (90/98). Heartbleed (2/2 detected), Web Attack – SQL Injection
(2/3) and Infiltration (2/6) have too few test examples for their recall to be meaningful, per the
assignment's instruction.

HistGradientBoosting misses 176 attacks and raises 102 false alarms on the test set (Fig. A19 cell output).
Missed attacks are concentrated in **Bot** (81 of 210 missed, 38.6 %) and, to a much smaller extent, **DoS
Hulk** (48 of 25,903 missed, 0.2 %), **Web Attack – Brute Force** (11 of 220, 5.0 %) and **Web Attack – XSS**
(8 of 98, 8.2 %); every other class loses at most a handful of flows. Comparing median feature values between
groups (`notebooks/05`, cell 15) shows that missed attacks (false negatives) look statistically close to
**benign** traffic — low `Flow Bytes/s` (≈17.6 vs ≈3,769 for correctly rejected benign flows) and low
`Flow Packets/s` (≈6.0), similar in shape to normal, low-volume connections — while detected attacks (true
positives) are much heavier flows (`Flow Duration` median ≈6.3 × 10⁷ µs, higher packet/byte counts). This
matches the Bot attack's design: compromised hosts send short, low-volume beacon-like traffic that
deliberately resembles ordinary background flows, so a flow-statistics-only detector struggles to separate
it from benign traffic using the same features that work well for high-volume floods such as DoS Hulk or
DDoS.

### D. Operational interpretation of FPR

For a SOC seeing 1,000,000 flows per day, the FPR of each model translates directly into daily false alerts
(`test_soc_cost_summary.csv`): **13,130/day** for Logistic Regression, **365/day** for HistGradientBoosting,
and **970/day** for the MLP. The MLP would generate roughly 2.7× more false alarms per day than the tree
model despite a comparable detection rate — a concrete, non-aggregate argument for preferring
HistGradientBoosting in a deployment where every alert needs a human look.

### E. Is the vendor's 99.9 % accuracy claim meaningful?

Not by itself. With ≈84.7 % of test flows benign, a trivial "always benign" classifier already scores 84.7 %
accuracy, so 99.9 % sounds more informative than it is. Even HistGradientBoosting, the strongest model here,
still misses 38.6 % of Bot traffic despite a near-perfect accuracy (99.92 %) and PR-AUC (0.9999). A bare
accuracy figure — especially one computed without the leakage-free splitting of Task 2 — says nothing about
recall on rare, low-volume attacks and nothing about whether duplicate flows crossed the train/test boundary
(Task 6 measures exactly that effect).

---

## Answers to the Task 4 and Task 5 questions

**What does `pos_weight` change in the loss, and how did you choose its value?**
`pos_weight` in `BCEWithLogitsLoss` multiplies the loss contribution of the positive (attack) class by a
constant factor — here, `n_negative / n_positive ≈ 5.54`, computed from the training split only. Without it,
a model could reach ~85 % accuracy by predicting BENIGN for everything while barely learning to recognise
attacks. The factor makes a missed attack cost the optimiser roughly 5.5 times more than a false alarm,
rebalancing the loss without altering the data itself (unlike oversampling), and it is computed strictly
from train so it introduces no leakage from validation or test.

**Why is early stopping done on the validation set and never on the test set?**
Stopping training based on a test-set metric turns the stopping point itself into a parameter fitted to the
test set, so the test set is no longer unseen data: the reported test performance would reflect how well the
stopping point was tuned to that particular sample, not how the model generalises. The validation set exists
precisely so the test set can stay untouched until the single, final evaluation that Task 5 requires.

**How large is the variation between seeds, and what does it mean for comparing models?**
Across three seeds, test PR-AUC was 0.9994 / 0.9995 / 0.9995 (mean 0.9995, std ≈ 0.0001) — a very small
spread, meaning the MLP converges reliably regardless of weight initialisation or batch order. Practically,
this sets a noise floor for model comparisons: the PR-AUC gap between the MLP and HistGradientBoosting
(0.99945 vs 0.99994 ≈ 0.0005) is about five times larger than the MLP's own seed-to-seed noise, so it is
unlikely to be just random variation — but a gap of 0.0001 between two models would be indistinguishable
from seed noise and should not be treated as a real difference.

**Why is PR-AUC the primary metric here and not accuracy?**
About 84.7 % of test flows are benign, so a classifier that never flags an attack already reaches 84.7 %
accuracy without detecting anything. PR-AUC summarises precision and recall on the positive (attack) class
across all thresholds, which is exactly the rare class a SOC cares about, and it is not inflated by the
benign majority the way accuracy is.

**Your FPR on the test set means how many false alarms per day for a SOC that sees 1 million flows per day?**
For HistGradientBoosting, FPR = 0.000365, so ≈365 false alerts/day (1,000,000 × 0.000365). For the MLP,
FPR = 0.00097 gives ≈970/day, and for Logistic Regression, FPR = 0.01313 gives ≈13,130/day — a difference of
more than one order of magnitude between the weakest and strongest model, purely from the false-alarm side.

**Is the vendor's claim of 99.9 % accuracy meaningful? Explain using your own results.**
No. Our best model (HistGradientBoosting) already reaches 99.92 % accuracy and still misses 38.6 % of Bot
traffic and several percent of two Web Attack subtypes; accuracy alone cannot reveal this because benign
flows dominate the test set. A meaningful claim needs PR-AUC, per-attack recall, and confirmation that the
splits are leakage-free (Task 2) — none of which a single accuracy number provides.

---

## Appendix A captions (Person 3)

- Fig. A12. Task 4: MLP model class (two hidden layers, ReLU, dropout; 16,641 trainable parameters).
- Fig. A13. Task 4: training loop with early stopping, seed 0 (console log, part 1).
- Fig. A14. Task 4: training loop with early stopping, seeds 1–2 (console log, part 2).
- Fig. A15. Task 4: learning curves — training/validation loss and validation PR-AUC per epoch.
- Fig. A16. Task 4: three-seed test PR-AUC (mean/std), trainable parameter count, per-seed training and
  inference time.
- Fig. A17. Task 5: test-set evaluation cell and metric table for all three models (Logistic Regression,
  HistGradientBoosting, MLP).
- Fig. A18. Task 5: confusion matrix of the best model (HistGradientBoosting), test set, threshold = 0.845.
- Fig. A19. Task 5: recall per attack label, all three models, with detected/total counts.

> **Note on screenshots A17–A19:** these must come from `notebooks/05_test_evaluation_all_models.ipynb`
> (the official, merged, three-model run), not from `Part_C/task4_task5_mlp_evaluation.ipynb` (an earlier,
> MLP-only draft with a `# TODO: merge in teammate B's rows` comment still in the code). Using the Part_C
> screenshots here would show a different "best model" (MLP, threshold 0.895) than the one named in this
> report (HistGradientBoosting, threshold 0.845) and would not match Table IV above.
