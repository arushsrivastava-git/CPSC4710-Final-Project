# Exploratory Data Analysis (Plan Step 6)

Scope: class balance across splits, raw vs. preprocessed feature skewness, empirical validation of Spambase's `log1p` transform (Decision D8), and training-split feature correlations (`|r| ≥ 0.90` and `|r| ≥ 0.95`) across all four datasets.

- Script: [`scripts/run_eda.py`](../scripts/run_eda.py)
- Tables: [`report/tables/eda_dataset_summary.md`](../report/tables/eda_dataset_summary.md), [`eda_spambase_log1p.md`](../report/tables/eda_spambase_log1p.md), [`eda_correlated_pairs.md`](../report/tables/eda_correlated_pairs.md)
- Figures: [`eda_fig1_distributions_and_skew.png`](../report/figures/eda_fig1_distributions_and_skew.png), [`eda_fig2_correlations.png`](../report/figures/eda_fig2_correlations.png)

---

## 1. Dataset Summary & Split Balance

| dataset | rows | features | train / val / test | positive rate (train/val/test) | `log1p` | raw \|skew\| med / max | preprocessed \|skew\| med / max | pairs \|r\|≥0.90 (≥0.95) |
|---|---|---|---|---|---|---|---|---|
| Breast Cancer | 569 | 30 | 397 / 86 / 86 | 0.373 / 0.372 / 0.372 | False | 1.47 / 5.57 | 1.47 / 5.57 | 22 (15) |
| Spambase | 4,601 | 57 | 3,220 / 690 / 691 | 0.394 / 0.394 / 0.394 | True | 8.21 / 38.79 | 4.35 / 17.30 | 1 (1) |
| MAGIC | 19,020 | 10 | 13,314 / 2,853 / 2,853 | 0.648 / 0.648 / 0.648 | False | 0.86 / 3.41 | 0.86 / 3.41 | 1 (1) |
| Covertype | 20,000 | 10 | 14,000 / 3,000 / 3,000 | 0.428 / 0.428 / 0.428 | False | 0.92 / 1.95 | 0.92 / 1.95 | 0 (0) |

Stratified splitting preserves class balance within 0.001 across `train`, `val`, and `test` on all four datasets.

---

## 2. Spambase `log1p` Validation (Decision D8)

Spambase features are non-negative counts/frequencies with extreme right skew (`median |skew| = 8.21`, `max = 38.79`). Applying `log1p` before standardization cuts skewness roughly in half and substantially improves a linear classifier (`LogisticRegression`, `C` chosen by validation AUC):

| preprocessing | median \|skew\| | p90 \|skew\| | max \|skew\| | val AUC | test accuracy | test AUC |
|---|---|---|---|---|---|---|
| raw + standardize | 8.21 | 18.50 | 38.79 | 0.9676 | 0.9276 | 0.9646 |
| `log1p` + standardize | **4.35** | **9.18** | **17.30** | **0.9775** | **0.9508** | **0.9784** |

This validates Decision D8 empirically (+2.32 percentage points test accuracy, +0.0138 AUC).

---

## 3. Correlated Feature Pairs (RQ5 Input)

All training-split pairs with `|r| ≥ 0.90` (total **24 pairs**: 22 in Breast Cancer, 1 in MAGIC, 1 in Spambase, 0 in Covertype; full list in [`eda_correlated_pairs.md`](../report/tables/eda_correlated_pairs.md)):
- **Breast Cancer:** 15 near-duplicate pairs (`|r| ≥ 0.95`) and 7 additional pairs (`0.90 ≤ |r| < 0.95`), dominated by size measurements (`mean/worst/error` of `radius`, `perimeter`, `area`, up to `r = 0.9978`).
- **Spambase:** `word_freq_857 / word_freq_415` (`r = 0.9918`).
- **MAGIC:** `fConc / fConc1` (`r = 0.9766`).
- **Covertype:** none above `0.90`.
