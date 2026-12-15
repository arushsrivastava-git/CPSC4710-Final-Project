# Target models and linear reference: datasets, training, accuracy

The white-box models that every later stage explains (Tabular ResNet, 4 datasets, 3 training seeds each), the data they were trained
on, and a global logistic-regression reference that shows how nonlinear each task is. All numbers come from the run files named below; the
raw per-seed rows are `runs/target_<dataset>_resnet/per_seed_results.csv`.
What this report does **not** contain: an exploratory data analysis (class balance by feature, correlations, near-duplicate feature
pairs), TabM or the plain-MLP reference target, and any hyperparameter search for the targets. None of those was done (section 7).

## 1. Datasets

Full provenance (sources, checksums, label conventions, preprocessing) is in `docs/DATA.md`. Summary:

| dataset | role | rows used | features | positive class (label 1) | positive rate | split train / val / test | preprocessing |
|---|---|---|---|---|---|---|---|
| Breast Cancer Wisconsin | near-linear control | 569 | 30 | malignant | 37% | 397 / 86 / 86 | standardize |
| Spambase | near-linear control | 4,601 | 57 | spam | 39% | 3,220 / 690 / 691 | `log1p`, then standardize |
| MAGIC Gamma Telescope | nonlinear, main | 19,020 | 10 | gamma (signal) | 65% | 13,314 / 2,853 / 2,853 | standardize |
| Covertype, binary | nonlinear, main | 20,000 (subsample of 495,141) | 10 continuous | Spruce/Fir | 43% | 14,000 / 3,000 / 3,000 | standardize |

- Splits are stratified 70/15/15 with `split_seed` 0, separate from the model seeds, so all three trained models of a dataset share the same test points.
  The scaler is fit on the training split only (D6, D7).
- **MAGIC and Covertype were added by this project; the proposal names only Breast Cancer and Spambase** (D16, needs group agreement). The reason is in section 4.
- **Covertype is a derived task** (classes 1 and 2 only, the 10 continuous features only, 20,000-row stratified subsample); that makes its accuracy
  not comparable with published Covertype numbers (D17, D18).
- Breast Cancer's test set has 86 rows, so one test error is 1.2 accuracy points. Differences of a few points on it are within noise.

## 2. The target model

| item | value |
|---|---|
| Architecture | Tabular ResNet (plain PyTorch, `src/models/tab_resnet.py`, after Gorishniy et al.): 4 residual blocks, width `d_main` 128, hidden factor 2, BatchNorm, first-layer dropout 0.1 |
| Activation | **GELU**, not the reference ReLU, so gradients are informative and smooth (D3) |
| Output | one **positive-class logit**, shape `(B,)`, not a probability (D4) |
| Parameters | 269,057 (Breast Cancer), 272,513 (Spambase), 266,497 (MAGIC and Covertype); differences come from the input width |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4, batch 64 (Breast Cancer) or 128, max 300 epochs |
| Stopping | early stopping on validation loss, patience 30, best weights restored (D10) |
| Seeds | 0, 1, 2 (different initialization and batch order; same data split) |
| Hardware | CPU (D12); 0.5 s to 41 s per model (table below) |
| Tuning | **none.** Architecture and optimizer were fixed in advance and not searched (D9, D11); the plan's hyperparameter-search step (docs/PROJECT_PLAN.md) was skipped |

## 3. Accuracy of the trained targets (test split)

Mean over the 3 seeds, with the standard deviation across seeds (sample SD, n = 3).

| dataset | test accuracy | test AUC | test log loss | train acc | val acc | epochs (best) per seed | seconds per model |
|---|---|---|---|---|---|---|---|
| Breast Cancer | 0.942 (SD 0.000) | 0.988 (SD 0.004) | 0.141 | 0.991 | 0.996 | 14, 80, 9 | 0.8 |
| Spambase | 0.950 (SD 0.004) | 0.982 (SD 0.001) | 0.164 | 0.964 | 0.943 | 3, 6, 11 | 2.5 |
| MAGIC | 0.876 (SD 0.003) | 0.932 (SD 0.001) | 0.304 | 0.901 | 0.887 | 69, 56, 72 | 26.5 |
| Covertype (binary) | 0.855 (SD 0.007) | 0.930 (SD 0.004) | 0.347 | 0.929 | 0.855 | 83, 107, 60 | 34.3 |

Per-seed values:

| dataset | seed 0 acc / AUC | seed 1 | seed 2 |
|---|---|---|---|
| Breast Cancer | 0.942 / 0.990 | 0.942 / 0.990 | 0.942 / 0.983 |
| Spambase | 0.954 / 0.981 | 0.951 / 0.981 | 0.946 / 0.983 |
| MAGIC | 0.879 / 0.932 | 0.875 / 0.931 | 0.875 / 0.933 |
| Covertype | 0.856 / 0.928 | 0.862 / 0.934 | 0.848 / 0.927 |

- The three seeds agree closely on every dataset (accuracy SD at most 0.7 points), so differences between the trained targets are small. The
  later explanation-faithfulness results still differ between seeds (baseline report, appendix C), so seed stability of *accuracy* does not imply stability of *explanations*.
- **Breast Cancer**: validation accuracy is 0.996 (86 rows), test 0.942; with 86 test rows that is 5 errors, and the validation set is not
  independent of model selection (early stopping), so the gap is partly a small-sample effect. Training stopped as early as epoch 9 to 14 for two seeds.
- **Spambase** stopped at epochs 3 to 11 (best), which means the model overfits quickly and early stopping is doing most of the regularization.
- **Covertype and MAGIC** are not near ceiling (85% to 88%), which is intended: a harder, more nonlinear task.
- Accuracy here is a sanity check of the targets, not a result of the project. Test-set labels were never used for any training or selection decision.

## 4. Linear reference: how nonlinear is each task?

A logistic regression fit on the same splits and preprocessing (`scripts/reference_logreg.py`, `runs/reference_logreg/results.json`). Regularization strength
`C` was picked from {0.01, 0.1, 1, 10} by validation AUC. This is a *global* comparison; the local one is in `docs/LOCAL_LINEARITY_REPORT.md`.

| dataset | C | logistic regression acc / AUC | ResNet acc / AUC (mean of 3 seeds) | ResNet minus LR (acc, AUC) |
|---|---|---|---|---|
| Breast Cancer | 0.1 | 0.977 / 0.986 | 0.942 / 0.988 | -3.5 pts, +0.002 |
| Spambase | 0.01 | 0.951 / 0.978 | 0.950 / 0.982 | -0.1 pts, +0.003 |
| MAGIC | 0.01 | 0.784 / 0.841 | 0.876 / 0.932 | **+9.2 pts, +0.091** |
| Covertype (binary) | 0.1 | 0.760 / 0.823 | 0.855 / 0.930 | **+9.5 pts, +0.106** |

- **Breast Cancer and Spambase are close to linear globally.** A plain logistic regression matches the ResNet (Breast Cancer: it is 3 test
  points better by accuracy, while the ResNet's AUC is slightly higher; Spambase: identical within noise). That is why they are treated only as
  **controls**, not as places where a nonlinear surrogate could show an advantage (D15). The project's premise ("the target is too complex for a linear
  surrogate") is not established for them.
- **MAGIC and Covertype are clearly nonlinear.** The ResNet beats the linear model by about 9 to 10 accuracy points and 0.09 to 0.11 AUC. This is the reason they were added (D16).
- Caveats: one logistic-regression fit per dataset, no repeated splits, `C` chosen on validation AUC only. The Spambase `log1p` choice (D8) was
  validated only for the linear model with `log1p` on; the no-`log1p` alternative was never compared (open item in D8).
  A global accuracy gap shows the *task* is nonlinear but does not by itself show that *local* behavior is; the local check does that.

## 5. What was verified about the trained models

- Checkpoints store the architecture config, scaler (mean, std), feature names and the split indices, so any later stage reconstructs the exact test set (`docs/DATA.md`).
- The same checkpoints are used by every later stage: local linearity check, baselines, and the V0 to V3 surrogates (all of them load
  `runs/target_<dataset>_resnet/seed_<k>/model.pt`).
- Output convention (positive-class logit, differentiable in the standardized input) is relied on by IG, SmoothGrad, Sobolev training and the surrogate loader.

## 6. Reproduction

```bash
python scripts/train_target.py --config configs/target_magic_resnet.yaml     # also the other three configs
python scripts/reference_logreg.py                                            # writes runs/reference_logreg/results.json
```

Each run directory holds `config.yaml`, `environment.json` (versions, git commit, config hash), `history.csv` (per-epoch losses), `metrics.json`
and `model.pt` for every seed, plus a paste-ready `summary.md`.

## 7. Limits and what is not done

1. **No EDA.** Class balance by split is reported above; feature distributions, correlations and near-duplicate feature pairs have not been analyzed.
   The correlated-feature question (RQ5) depends on this and has no data yet. Plan step 6 is open.
2. **No hyperparameter search** for the targets (D9). A tuned or larger ResNet could change accuracies and how nonlinear the models are locally.
3. **Other targets are not trained:** TabM and the plain MLP reference (not done when this report was written; a small plain MLP was later trained for the architecture contrast in `docs/OPTION2_REPORT.md`). Claims about how the surrogate advantage scales with target complexity (RQ3/RQ4) need them.
4. **Three seeds only**, with the same data split; variation due to the split is not measured.
5. **The datasets differ from the proposal** (two added, Covertype derived and subsampled): needs group agreement (D16).
6. **Breast Cancer's test set is tiny** (86 rows): accuracy comparisons there are not reliable to better than about 2 to 3 points.
