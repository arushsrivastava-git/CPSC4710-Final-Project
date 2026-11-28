# Experiment log

One row is appended automatically by `scripts/train_target.py` for each run. Add hand-written
notes (why a run was done, what was learned) in the last column or in the sections below.
`*` after a git commit means the working tree had uncommitted changes when the run started.

| when | run | config hash | git | seeds | test accuracy | test AUC | notes |
|---|---|---|---|---|---|---|---|
| 2026-11-03 15:09 | `target_breast_cancer_resnet` | `4e4b16fe` | `69f89d8` | 3 | 0.9419 ± 0.0000 | 0.9877 ± 0.0039 | train target (breast_cancer); see runs/target_breast_cancer_resnet/ |

## Notes

### 2026-11-03 — `target_breast_cancer_resnet` (first target model)
- Tabular ResNet, 269,057 parameters, 3 seeds, fixed split (397 / 86 / 86).
- Test accuracy 94.19% (all 3 seeds identical: 81/86 correct), test AUC 0.988 ± 0.004,
  test log-loss 0.141 ± 0.020. Train accuracy 99.1%, val accuracy 99.6%.
- Observations for the report: (1) the gap between val (near-perfect) and test (94.2%) is
  within noise for 86-sample splits, since one error moves accuracy by about 1.2 points;
  (2) best epochs varied widely (9 to 80), so early stopping on an 86-sample validation set
  is noisy; (3) training takes under 1.5 s per seed.
- Not done yet: hyperparameter search, the "target is complex enough" check, Spambase run.
| 2026-11-03 15:17 | `target_spambase_resnet` | `2cef5482` | `69f89d8*` | 3 | 0.9503 ± 0.0036 | 0.9815 ± 0.0010 | train target (spambase); see runs/target_spambase_resnet/ |

### 2026-11-03 — `target_spambase_resnet`
- Same architecture (272,513 parameters), 3 seeds, split 3,220 / 690 / 691, `log1p` then standardize.
- Test accuracy 95.03% ± 0.36, test AUC 0.9815 ± 0.0010, test log-loss 0.164 ± 0.006.
  Train accuracy 96.4%, val accuracy 94.3%.
- Best epochs were 3, 6 and 11: the model starts overfitting almost immediately, so training
  was cut off early (train accuracy only 96.4%). Not tuned; a smaller learning rate, more
  dropout or more weight decay might help. Worth stating as a limitation.
- Per-seed test accuracy was 0.9537, 0.9508 and 0.9465 (659, 657 and 654 of 691 correct), so
  seeds differ by about 5 test samples.

### 2026-11-03 — linear reference (`scripts/reference_logreg.py`)
Logistic regression, same splits and preprocessing, C chosen on the validation split.

| dataset | ResNet test acc | ResNet test AUC | logistic reg. test acc | logistic reg. test AUC |
|---|---|---|---|---|
| Breast Cancer (86 test) | 94.19% | 0.988 | **97.67%** | 0.986 |
| Spambase (691 test) | 95.03% | 0.982 | 95.08% | 0.978 |

- **Finding:** the linear model is as good as the ResNet (better on Breast Cancer, tied on
  Spambase). Globally, both tasks look nearly linear, which weakens the "complex target"
  premise (design decision D15).
- This is a global comparison. What matters for the project is how well a linear surrogate
  matches the ResNet *locally*, which is the planned complexity check (README step 17).
  Do that next before building the nonlinear surrogate.
- Caveat: the ResNet was not tuned, so it may simply be under-trained rather than the task being linear.
| 2026-11-03 15:22 | `target_magic_resnet` | `010f9a86` | `69f89d8*` | 3 | 0.8762 ± 0.0025 | 0.9323 ± 0.0010 | train target (magic); see runs/target_magic_resnet/ |
| 2026-11-03 15:24 | `target_covtype_binary_resnet` | `a2ea09d6` | `69f89d8*` | 3 | 0.8552 ± 0.0072 | 0.9296 ± 0.0039 | train target (covtype_binary); see runs/target_covtype_binary_resnet/ |

### 2026-11-03 — nonlinear datasets: MAGIC and binary Covertype
Same ResNet architecture and training recipe as before (not tuned), 3 seeds each; the linear reference
is the same logistic regression (`scripts/reference_logreg.py`, now covering four datasets).

| dataset | n test | ResNet test acc | ResNet test AUC | logistic reg. test acc | logistic reg. test AUC | acc gap |
|---|---|---|---|---|---|---|
| Breast Cancer | 86 | 94.19% ± 0.00 | 0.988 | 97.67% | 0.986 | -3.5 |
| Spambase | 691 | 95.03% ± 0.36 | 0.982 | 95.08% | 0.978 | -0.1 |
| **MAGIC** | 2,853 | **87.62% ± 0.25** | 0.932 | 78.41% | 0.841 | **+9.2** |
| **Covertype (binary)** | 3,000 | **85.52% ± 0.72** | 0.930 | 76.03% | 0.823 | **+9.5** |

- **Finding:** on MAGIC and Covertype the ResNet clearly beats a linear model (about 9 to 10 accuracy points,
  about 0.09 to 0.11 AUC), unlike on Breast Cancer and Spambase. These tasks have real nonlinear structure,
  so they are better testbeds for the project's premise.
- ResNet details: 266,497 parameters, MAGIC mean best epoch 65.7 and about 26 s per seed; Covertype mean best
  epoch 83.3 and about 34 s per seed. Covertype train accuracy is 92.9% against 85.5% test, so some overfitting remains.
- **Caveats:** (1) a global accuracy gap does not prove that the ResNet is nonlinear in a small neighborhood,
  which is what matters for the surrogates, so the local check (README step 17) is still required; (2) linear
  C was chosen from only four values on the validation split; (3) the ResNet is untuned, so the gap could grow
  or shrink with tuning; (4) Covertype uses only continuous features and a 20k subsample (D17, D18).
- Commands: `scripts/train_target.py --config configs/target_magic_resnet.yaml` (hash `010f9a86`) and
  `configs/target_covtype_binary_resnet.yaml` (hash `a2ea09d6`).

### 2026-11-03 — local linearity check (README step 17)
Run: `scripts/local_linearity_check.py --config configs/local_linearity_check.yaml` (config hash `82315860`).
Full table: `runs/local_linearity_check/summary.md`; per-point data: `per_point.csv`; figure: `local_linearity.png`.
Setup: seed-0 checkpoint of each target; per test point and sigma, a linear (ridge) surrogate is fit to the
ResNet's logit on 5,000 Gaussian neighborhood samples and scored on 5,000 independent ones. Test points:
100 random per dataset (all 86 for Breast Cancer). Time: about 20 to 40 s per dataset.

Median R^2 of the linear surrogate against the ResNet logit (median mean-gradient cosine in brackets):

| dataset | sigma 0.1 | 0.25 | 0.5 | 1.0 | 2.0 |
|---|---|---|---|---|---|
| Breast Cancer | 0.990 (0.999) | 0.990 (0.996) | 0.959 (0.986) | 0.907 (0.961) | 0.909 (0.934) |
| Spambase | 0.989 (0.999) | 0.988 (0.995) | 0.956 (0.983) | 0.916 (0.953) | 0.890 (0.916) |
| **MAGIC** | 0.837 (0.870) | **0.608 (0.587)** | **0.600 (0.486)** | **0.620 (0.488)** | **0.685 (0.530)** |
| **Covertype** | 0.887 (0.908) | **0.684 (0.673)** | **0.586 (0.526)** | **0.587 (0.506)** | **0.591 (0.547)** |

- **Result:** the ResNet is locally close to linear on Breast Cancer and Spambase (the linear surrogate
  reaches R^2 above 0.95 up to sigma 0.5, and 0% of test points fall below R^2 0.9 except 12% for Breast
  Cancer at sigma 0.5), but strongly nonlinear on MAGIC and Covertype. For MAGIC and Covertype at
  sigma >= 0.5, the linear surrogate explains only about 60% of the logit variance, its gradient points
  in a very different direction from the ResNet's (cosine about 0.5), and 90 to 100% of test points fail the
  R^2 < 0.9 threshold. Class agreement drops to about 0.77 to 0.85 there.
- **Interpretation for the project:** MAGIC and Covertype give a linear LIME-style surrogate real room to
  fail, which is what a nonlinear surrogate is meant to fix. Breast Cancer and Spambase are useful as
  controls where the new method should not be expected to help much.
- **Caveats to state in the report:**
  1. Seed-0 checkpoint only; other seeds and untuned models could differ.
  2. sigma is in standardized units, and radius grows as sigma*sqrt(d): sigma=1 is a much bigger
     neighborhood for Spambase (d=57) than for MAGIC (d=10), so compare datasets at equal sigma with care.
  3. Large sigma (1 to 2) leaves the data distribution, so those neighborhoods are off-manifold and the ResNet
     is evaluated where it was never trained. The more trustworthy range is sigma 0.1 to 0.5.
  4. On MAGIC at sigma 0.1, 57% of points already fail R^2 < 0.9 with a wide IQR (0.57 to 0.96), so some of
     the ResNet's nonlinearity is very local. This could partly reflect a rough (non-smooth) learned function;
     not investigated. If the ResNet is rough, Sobolev matching may be harder.
  5. R^2 and cosine thresholds are tentative; ridge alpha 0.001 was not tuned.
  6. "Gradient cosine at x0" falls toward 0 for MAGIC at sigma 2 because the linear fit averages over a
     huge region while the gradient at x0 is local, so it measures different things at large sigma.

### 2026-11-03 — baseline explainers scored with fid+/fid- (README steps 14 to 17, 24)
Run: `scripts/run_baselines.py --config configs/baselines.yaml` (config hash `62bcbd58`); about 25 s per dataset
(under 2 minutes in total) on the laptop CPU. Full table: `runs/baselines/summary.md`; per-point data:
`per_point.csv`; attributions: `attributions.npz`. Same 100 random test points per dataset as the local check
(all 86 for Breast Cancer), seed-0 checkpoints, x' = 0.

Methods: IG and SmoothGrad on the target (direct baselines), SmoothGrad x input, gradient x input, LIME-style
linear surrogate at sigma 0.25 and 0.5, and a random ranking. Scores are against the target.

Raw-logit means (fid+ higher is better, fid- lower is better):

| dataset | IG fid+ / fid- | LIME-linear (sigma 0.5) fid+ / fid- | random fid+ / fid- | Spearman of LIME-linear vs IG |
|---|---|---|---|---|
| Breast Cancer | 3.95 / 0.38 | 3.83 / 0.44 | 1.90 / 1.85 | 0.90 |
| Spambase | 3.70 / 0.14 | 3.63 / 0.16 | 1.82 / 1.76 | 0.91 |
| **MAGIC** | 3.90 / 0.54 | 3.54 / 0.94 | 2.36 / 2.41 | 0.65 |
| **Covertype** | 4.35 / 0.83 | 4.30 / 1.00 | 2.89 / 2.62 | 0.64 |

- **Sanity checks passed:** IG completeness error is at most 0.0076 logits (mean at most 0.0007); every real
  method is far better than random on both metrics; unit tests confirm the metrics prefer the true ranking on a
  linear model with known weights.
- **Near-linear controls (Breast Cancer, Spambase):** the LIME-style linear surrogate is nearly
  indistinguishable from IG on the target (fid+ within about 0.1 logit, fid- within about 0.06; rank agreement
  about 0.9). Nothing here for a nonlinear surrogate to improve, as expected.
- **Nonlinear datasets (MAGIC, Covertype):** the linear surrogate's explanations are less faithful than IG on
  the target, mainly on **fid-** (sufficiency): MAGIC 0.94 to 0.95 vs 0.54, Covertype 1.00 to 1.15 vs 0.83.
  fid+ is about the same (differences are inside the noise at this sample size). Rank agreement with IG falls
  to about 0.65. This is the gap a nonlinear surrogate is meant to close. **It is a gap relative to IG on the
  target, not yet a result about the nonlinear surrogate.**
- SmoothGrad (plain mean gradient) is the weakest real method, since it ignores the (x - x') scaling; its
  `x input` version is close to IG.
- **Caveats:** (1) 100 points, one checkpoint, no confidence intervals or significance tests yet, so small
  differences should not be interpreted; (2) fid+/fid- use the same reference x' as IG, which may favor IG (D28);
  (3) the normalized fid columns are unreliable (D25), so use raw values and medians; (4) the linear
  baseline has not been cross-checked against the `lime` package; (5) SmoothGrad parameters are untuned.

### 2026-11-03 — CORRECTION and full baseline analysis (report/BASELINE_REPORT.md)
Ran the same baseline pipeline and local-fit check on ResNet seeds 1 and 2 (`configs/baselines_seed{1,2}.yaml`,
`configs/local_linearity_check_seed{1,2}.yaml`) and a full analysis (`scripts/analyze_baselines.py`, ~85 s).
- **Correction:** the entry above ("baseline explainers scored with fid+/fid-") concluded that on MAGIC and
  Covertype the linear surrogate is less faithful than IG, mainly on fid-. That was seed 0 only. Across seeds the
  fid- gap is MAGIC +0.41/-0.10/+0.03 and Covertype +0.18/-0.17/+0.07 (sigma 0.5); only MAGIC seed 0 is
  significant. The claim is withdrawn (D29).
- **Replicated:** the poor local linear fit on MAGIC and Covertype holds on all three seeds (D30).
- **New findings:** (1) rank agreement between LIME-linear and IG after removing the |x| factor is 0.88/0.90 on
  Breast Cancer/Spambase but 0.58/0.42 on MAGIC/Covertype; on MAGIC the linear sign agrees with IG on only 54% of
  IG's top-5 features (chance 52%); (2) infidelity separates the methods more than fid+/fid- (MAGIC IG 11.1 vs
  linear 43.6 to 49.6), seed 0 only; (3) the ordering IG >= linear is unchanged with an opposite-class-mean removal
  baseline; (4) the randomization test passes only after removing the |x| factor (D31).
- Full tables, figures and discussion: `report/BASELINE_REPORT.md`.

### 2026-11-21 — V0 MLP surrogate tuning (docs/SURROGATE_V0.md)
Three stages on validation points, rule fixed beforehand (`runs/surrogate_v0_ablation_stage{1,2}`, `stage3_ck{0,1,2}`;
configs `configs/surrogate_ablation_*.yaml`). Frozen: depth 4, width 128, SiLU, lr 3e-3, 600 epochs (`configs/surrogate_v0.yaml`).
- Stage 1 (one factor at a time): SiLU/GELU best, ReLU clearly worse, dropout always hurts, capacity matters up to width 128.
- Stage 2 (grid): six configs within 0.002 gcos; the rule picked depth 4, width 128, SiLU (gcos 0.9749, R^2 0.989).
- Stage 3 (20 fresh points x 4 datasets, ResNet seeds 0/1/2): winner beats default by +0.012 to +0.014 gcos on all three.
- Not yet scored on the test points.

### 2026-11-21 — V1/V2/V3 implemented; tuning stage 1 (docs/SURROGATE_V1_V3.md)
Implemented the Sobolev (V1), cosine-gradient (V2) and Sobolev+MMD (V3) losses in `src/surrogates/mlp.py` (43 tests pass;
V0 through the new trainer reproduces the old results to 1e-16). V3 definition is my choice and needs group agreement (D41).
- `runs/surrogate_tune_stage1/` (80 validation points, 11 configs, 12,600 s wall): lambda sweep {0.01..100}.
  V1 lambda 10: gcos 0.9928, R^2 0.9976 vs V0 0.9749 / 0.9890 (paired dgcos +0.018 [+0.012, +0.024]); V2 lambda 10: 0.9922 / 0.9971.
  Linear baseline: gcos 0.717, R^2 0.740. lambda flat from 1 to 100. About half of the lambda >= 1 fits hit the 600-epoch cap.
- Protocol was reduced afterwards for compute (D47). Stage 2 (`runs/surrogate_tune_stage2/`) is running: lr 1e-2 and 1200 epochs
  for V1/V2, V3 mu in {0.1, 1, 10}.

### 2026-11-21 — V1/V2/V3 tuning stage 2 (reduced protocol) and freeze
`runs/surrogate_tune_stage2/` (40 validation points, 8 configs, 3,095 s): lr 1e-2 and 1200 epochs for V1/V2, V3 mu in {0.1, 1, 10}.
All configs on a plateau (gcos 0.9919 to 0.9927, R^2 0.9966 to 0.9973; paired vs V0 about +0.018 gcos). V3 shows no benefit over V1.
Frozen by the pre-registered rule: `configs/surrogate_v{1,2,3}.yaml` (D52). Final test-point scoring launched next
(`configs/surrogates_final_ck{0,1,2}.yaml`).


### 2026-11-22/23 — Final scoring of V0 to V3 on the test points; report and saved models
Runs `runs/surrogates_final_ck{0,1,2}/` (frozen `configs/surrogate_v{0,1,2,3}.yaml`; 386 + 120 + 120 tasks, 1,930 + 600 + 600 rows including the
linear baseline). Wall time 19 h, 1 h and 9 h: the machine was under heavy other load (load average up to 124, D56), so per-fit times are not cost.
Nothing failed; fits are deterministic. Models for ResNet seed 0 saved to `artifacts/surrogates/` (1,544 files, 326 MB).
- Headline (seed 0, test points, macro over datasets): linear R^2 0.763 / gcos 0.750; V0 0.992 / 0.980; V1 0.998 / 0.994; V2 0.998 / 0.994; V3 0.998 / 0.994.
- V1 minus V0: +0.0151 gcos [+0.0133, +0.0170] over 626 paired fits, 100% win rate; by dataset +0.0004, +0.0008, +0.0106 (MAGIC), +0.0471 (Covertype).
- V1, V2, V3 tied (|d gcos| <= 0.002). V3's MMD term: -0.0001 gcos vs V1, null result confirmed on test points (D53).
- All MLP variants pass the R^2/gcos gate on 100% of points; the linear baseline on 47% (MAGIC 1%, Covertype 0%). Worst points are all Covertype.
- Fidelity away from the cloud is lower (path gcos 0.89 to 0.93, 2x-wide 0.92 to 0.95 macro; Covertype V1 0.77 / 0.85).
- Same ranking on ResNet seeds 0, 1, 2.
- Also this session: one-fit benchmark of the Apple GPU (no speedup, D59); clean single-worker timing run (D56); `scripts/analyze_surrogates.py` first run
  (legend overlap in fig 4 fixed; `--timing_run` option added).
- Written: `docs/SURROGATE_REPORT.md`, `docs/SURROGATE_MODELS.md`, `report/tables/surrogate_*.md`, `report/figures/surrogate_fig{1..6}_*.png`.

### 2026-11-24 — Reports written for the earlier stages that lacked one
`docs/TARGET_MODELS_REPORT.md` (datasets, ResNet training, per-seed accuracy and AUC, logistic-regression reference) and
`docs/LOCAL_LINEARITY_REPORT.md` (linear surrogate vs ResNet, 5 sigmas, 3 seeds). No new runs: both are written from `runs/target_*`,
`runs/reference_logreg/` and `runs/local_linearity_check*/`. README status rows for V0 and V1 to V3 updated (they still said "not scored" / "in progress").

### 2026-11-27 — Downstream explainers & evaluation on saved V0–V3 surrogates (`runs/surrogate_explainers/`)
Runs: `scripts/run_surrogate_explainers.py --config configs/surrogate_explainers.yaml` (config hash `8df5fc2b`, 10.6 s total) and
`scripts/analyze_surrogate_explainers.py --config configs/surrogate_explainers.yaml`.
Evaluated `ig`, `smoothgrad`, `smoothgrad_x_input`, and `grad_x_input` on all 1,544 saved surrogates (`artifacts/surrogates/`, seed-0 ResNet,
`sigma = 0.5`, same 86/100 test points as `runs/baselines/`). Shared metric helpers added in `src/metrics/explanation_metrics.py` (46 tests pass).
- **V1 IG vs LIME-linear (`sigma = 0.5`):** on MAGIC, `V1 IG` beats LIME-linear on `fid-` (`0.54` vs `0.94`, `p = 0.0156`, Holm `p = 0.188`), cuts
  mask infidelity 4x (`11.98` vs `49.56`, 86% win rate, Holm `p = 2.19e-14`), raises input-free Spearman vs Direct IG (`0.58 -> 0.91`) and top-5
  sign agreement (`0.54 -> 0.99`). On Covertype, `fid-` (`0.90` vs `1.00`) and infidelity (`10.74` vs `10.13`) are within noise, while input-free
  Spearman rises `0.42 -> 0.75` and sign agreement `0.79 -> 0.95`. On Breast Cancer, `V1 IG` beats LIME-linear on both `fid+` (`+0.082`, Holm
  `p = 0.022`) and `fid-` (`-0.042`, Holm `p = 0.012`).
- **V1 vs V0:** `V1 IG` improves input-free rank alignment vs Direct IG on MAGIC (`0.91` vs `0.84`) and Covertype (`0.75` vs `0.68`) and cuts
  MAGIC `fid-` (`0.54` vs `0.72`, uncorrected `p = 0.0445`). V1, V2, and V3 are tied on downstream explanation metrics.
- **Surrogate vs Direct:** `V1 SG×in` matches `Direct SG×in` (`0.99–1.00` input-free Spearman). `V1 IG` matches `Direct IG` on `fid+/fid-`
  (`0.54` vs `0.54` on MAGIC `fid-`) without surpassing it, and trails `Direct IG` on Covertype infidelity (`10.74` vs `6.99`, Holm `p = 2.04e-09`)
  due to path extrapolation (`path_gcos = 0.77`, `mean |Δ total effect| = 1.83` logits). Still, `V1 IG` beats `V1 SG×in` on Covertype infidelity,
  rank agreement, and sign agreement (`p <= 1.4e-05`).
- **Correlated features (RQ5):** `V1 IG` keeps within-pair ranking flips vs Direct IG at `2.9–3.0%` across Breast Cancer (22 pairs), Spambase, and
  MAGIC (`fConc/fConc1`), vs `8.5–20%` for LIME-linear and `9.7–17%` for `SG×in`.
- Written: `docs/SURROGATE_EXPLAINERS_REPORT.md`, `report/FINAL_REPORT.md`, `report/tables/surrogate_exp_*`, `report/figures/surrogate_exp_fig*`.

### 2026-11-27 — Option 1 additions: EDA, Covertype IG-path fix, and clean idle timing
- **EDA (`scripts/run_eda.py`):** Computed split balance, raw/preprocessed skewness, and correlation matrices (`docs/EDA_REPORT.md`,
  `report/tables/eda_*.md`, `report/figures/eda_fig*.png`). Validates Spambase `log1p` (D8): median `|skew|` drops `8.21 -> 4.35`,
  and logistic regression test accuracy rises `92.76% -> 95.08%` (`AUC 0.9646 -> 0.9784`). Found 24 correlated pairs (`|r| >= 0.90`:
  22 Breast Cancer, 1 Spambase, 1 MAGIC, 0 Covertype).
- **Covertype IG-path diagnosis & fix (`scripts/test_covertype_path_fix.py`):** On all 100 Covertype points, distance `||x0||` from
  `x'=0` correlates with `path_gcos` (`rho = -0.440`, `p = 4.55e-06`) and infidelity penalty (`rho = +0.446`, `p = 3.32e-06`). Using
  an in-ball baseline `x'_ball` erases the `V1 IG` vs `Direct IG` infidelity gap (`2.07` vs `2.06`, `p = 0.77`, raw Spearman `0.940`).
  Retraining `V1` (`depth=4, width=128, SiLU, lam=10`) on 20 Covertype points with the same 4,000-sample budget split 80/20 (3,200 cloud + 800
  noisy IG-path) keeps in-cloud `gcos` (`0.985 -> 0.983`), lifts `path_gcos` (`0.657 -> 0.997`), eliminates `|Δ total effect|` (`2.48 -> 0.01`),
  matches `Direct IG` infidelity (`14.83 -> 9.47` vs `9.45`; `21.05 -> 13.80` vs `13.80` on the 10 worst points), and lifts input-free Spearman
  `0.729 -> 0.995` (`docs/COVERTYPE_PATH_DIAGNOSIS.md`, `report/figures/covertype_path_fix.png`).
- **Clean timing (`configs/surrogates_timing_clean.yaml`, 2478s):** Re-ran single-worker timing on an idle machine (load ~2.0) and
  regenerated `report/tables/surrogate_cost.md` and `report/figures/surrogate_fig6_cost.png`. Median fit time (1 thread): V0 `3.12 s`
  (`0.010 s/epoch`), V1 `17.05 s` (`5.5x` V0; `0.020 s/epoch` on P-cores), V2 `12.77 s`, V3 `37.47 s` (`0.062-0.065 s/epoch` on P-cores).
  Three background fits still experienced ~10x–30x macOS E-core scheduling slowdowns, inflating mean `train_seconds` (`V1` mean `119.3 s`).

### 2026-11-27 — Option 2 extended experiments (`docs/OPTION2_REPORT.md`)
- **Multi-seed replication (`configs/surrogates_nonlinear_ck{1,2}.yaml`, `scripts/run_multiseed_explainers.py`):** Trained & saved `V0` and `V1`
  on MAGIC & Covertype for ResNet seeds 1 and 2 (100 pts each), giving `n = 300` paired observations per dataset across seeds 0, 1, 2.
  MAGIC infidelity (`V1 IG 9.60` vs `LIME-linear 35.16`, Holm `p = 7.22e-38`) and input-free rank agreement (`MAGIC 0.94` vs `0.88` vs `0.59`;
  `Covertype 0.75` vs `0.66` vs `0.42`, Holm `p <= 1.5e-08`) replicate across all 3 seeds; pooled `fid-` differences stay within noise.
- **Target architecture contrast (`scripts/run_target_arch_contrast.py`, 40 pts/dataset):** Compared GELU ResNet, ReLU ResNet (`87.6%` MAGIC,
  `85.8%` Covertype), and Small MLP (`2,497` params, `87.1%` MAGIC, `81.8%` Covertype). On ReLU ResNet, smooth `V1 IG` beats `Direct IG` on
  `fid-` on both datasets (MAGIC `0.580` vs `0.793`; Covertype `0.961` vs `1.191`) and beats `LIME-linear` on MAGIC (`p = 0.011`). On Small MLP,
  `LIME-linear` improves sharply (`infidelity 8.01` vs `49.65`), confirming `RQ3` target-complexity scaling.
- **Sigma/size ablation & `lime` cross-check (`scripts/run_sigma_size_and_lime.py`):** `sigma = 0.5, d4xw128` outperforms `sigma = 0.25`,
  `sigma = 1.0`, and `d2xw64` on alignment and `path_gcos`. Uniform ridge matches exponential-kernel weighted ridge (`Spearman >= 0.985`)
  and agrees closely with official `lime` on near-linear controls (`0.89–0.90`).
- Written: `docs/OPTION2_REPORT.md`, `report/tables/{multiseed_*,target_arch_*,sigma_size_ablation.*,lime_crosscheck.*}`, `report/figures/option2_fig{1,2,3}_*.png`.
| 2026-11-27 19:05 | `target_magic_relu_resnet` | `9e00aa94` | `cccc113` | 1 | 0.8759 ± 0.0000 | 0.9330 ± 0.0000 | train target (magic); see runs/target_magic_relu_resnet/ |
| 2026-11-27 19:06 | `target_covtype_relu_resnet` | `139acb2d` | `cccc113*` | 1 | 0.8577 ± 0.0000 | 0.9292 ± 0.0000 | train target (covtype_binary); see runs/target_covtype_relu_resnet/ |
| 2026-11-27 19:06 | `target_magic_small_mlp` | `f571e0b9` | `cccc113*` | 1 | 0.8714 ± 0.0000 | 0.9260 ± 0.0000 | train target (magic); see runs/target_magic_small_mlp/ |
| 2026-11-27 19:06 | `target_covtype_small_mlp` | `8e69c731` | `cccc113*` | 1 | 0.8180 ± 0.0000 | 0.8983 ± 0.0000 | train target (covtype_binary); see runs/target_covtype_small_mlp/ |
