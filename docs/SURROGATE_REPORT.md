# V0 to V3 surrogate report (non-interpretability results)

Scope: how well each per-point MLP surrogate reproduces the target Tabular ResNet's positive-class logit and its input gradient, how robust
that is, and what it costs. **Downstream explainability (`fid⁺`/`fid⁻`, IG, SmoothGrad, infidelity, sensitivity, agreement, correlated features, and path-fidelity link) has since been completed and is reported in [`docs/SURROGATE_EXPLAINERS_REPORT.md`](SURROGATE_EXPLAINERS_REPORT.md).**

Everything here is computed on **test points never used for tuning**, with hyperparameters frozen beforehand
(`configs/surrogate_v{0,1,2,3}.yaml`; tuning history in `docs/SURROGATE_V0.md` and `docs/SURROGATE_V1_V3.md`).
Raw rows: `runs/surrogates_final_ck{0,1,2}/per_point.csv`. Tables: `report/tables/surrogate_*.md`. Figures: `report/figures/surrogate_fig*.png`.
Regenerate with `scripts/analyze_surrogates.py` (command in section 9).

## 1. Setup

| item | value |
|---|---|
| Target | Tabular ResNet, positive-class logit, 3 trained checkpoints (seeds 0, 1, 2) per dataset |
| Datasets | Breast Cancer, Spambase (near-linear controls); MAGIC, binary Covertype (nonlinear, the main datasets) |
| Neighborhood | `z = x0 + 0.5 * eps`, standardized units; 4,000 train, 1,000 early-stopping, 5,000 held-out evaluation samples |
| Points | ResNet seed 0: 100 test points per dataset (Breast Cancer: all 86), the same points as the baselines. Seeds 1 and 2: 30 per dataset. One surrogate init per point |
| Surrogate | MLP depth 4, width 128, SiLU, 53k parameters, AdamW, batch 256; the same for V0 to V3, only the loss differs |
| Losses | V0 outputs; V1 outputs + gradient energy error (lambda 10); V2 outputs + gradient cosine (lambda 10); V3 = V1 + MMD on probabilities (mu 10) |
| Linear baseline | LIME-style ridge fit on the same neighborhood, scored with the same code |
| Metrics | R^2 and class agreement of outputs; gradient cosine (`gcos`) and relative L2 gradient error on held-out samples; error and gradient cosine at `x0`; **path** = along the segment from the zero baseline to `x0`; **wide** = held-out cloud with 2x sigma. Neither path nor wide was used in tuning or training |
| Gate | R^2 >= 0.9 and gcos >= 0.8 (pre-specified in the project spec). Strict gate: R^2 >= 0.95 and gcos >= 0.9 |
| Aggregation | mean over points within a dataset, then equally over the four datasets ("macro"); 95% CIs are bootstrap over points |

## 2. Headline (ResNet seed 0, test points)

| surrogate | R^2 | class agree | gcos | grad rel err | gcos at x0 | path gcos | wide gcos | gate | strict gate |
|---|---|---|---|---|---|---|---|---|---|
| Linear (LIME-style) | 0.763 | 0.905 | 0.750 | 0.545 | 0.765 | 0.598 | 0.714 | 47% | 29% |
| V0 output only | 0.992 | 0.987 | 0.980 | 0.114 | 0.993 | 0.891 | 0.919 | 100% | 95% |
| V1 Sobolev | 0.998 | 0.995 | 0.994 | 0.055 | 0.999 | 0.928 | 0.953 | 100% | 100% |
| V2 cosine grad | 0.998 | 0.994 | 0.994 | 0.059 | 0.999 | 0.928 | 0.952 | 100% | 100% |
| V3 Sobolev + MMD | 0.998 | 0.994 | 0.994 | 0.056 | 0.999 | 0.929 | 0.953 | 100% | 100% |

(Full table with more columns: `report/tables/surrogate_headline.md`.)

**Findings.**
1. All four MLP variants are far better than the linear baseline, and the linear baseline fails the gate on 53% of points overall: on
   MAGIC it passes on 1% of points and on Covertype on 0%.
2. V1, V2 and V3 reduce V0's gradient error by about half (relative error 0.114 to 0.055) and move gcos from 0.980 to 0.994.
3. V1, V2 and V3 are **practically indistinguishable** (section 4). The choice between them is not a fidelity question.
4. Fidelity degrades away from the training cloud for every variant (path and 2x-wide gcos 0.89 to 0.93 vs 0.98 to 0.99 in-cloud).
   Gradient training narrows but does not remove that gap.

## 3. By dataset (ResNet seed 0, test points; gcos / R^2)

| dataset | n | Linear | V0 | V1 | V2 | V3 |
|---|---|---|---|---|---|---|
| Breast Cancer | 86 | 0.985 / 0.949 | 0.9996 / 0.9996 | 0.9999 / 1.0000 | 1.0000 / 1.0000 | 0.9999 / 1.0000 |
| Spambase | 100 | 0.984 / 0.959 | 0.9994 / 0.9995 | 0.9999 / 1.0000 | 1.0000 / 1.0000 | 0.9999 / 1.0000 |
| MAGIC | 100 | 0.510 / 0.582 | 0.985 / 0.998 | 0.997 / 0.9996 | 0.997 / 0.9995 | 0.997 / 0.9996 |
| Covertype | 100 | 0.522 / 0.561 | 0.937 / 0.972 | 0.980 / 0.994 | 0.978 / 0.993 | 0.980 / 0.994 |

(95% CIs for every cell, plus path and wide columns: `report/tables/surrogate_by_dataset.md`.)

- **Near-linear controls.** Even the linear baseline reaches gcos 0.98; the MLPs reach 0.9994 to 1.0000. The room for improvement is tiny, as expected for these datasets.
- **MAGIC.** The linear surrogate is not usable (R^2 0.58, gcos 0.51). V0 already gets gcos 0.985. Gradient training adds +0.011.
- **Covertype is the hard case.** V0 reaches R^2 0.972 and gcos 0.937, and 31% of its points have class agreement below 0.95 and 20% fail the strict gate.
  Gradient training adds +0.047 gcos and +0.024 R^2, and the strict gate pass rate goes from 80% to 100%.
  Even so, its path gcos is only 0.77 and its 2x-wide gcos 0.85 for V1: **on Covertype, the surrogates are faithful in the training cloud but much less so away from it.**

## 4. Paired comparisons (same points, neighborhoods and init seeds; all 3 ResNet seeds pooled, 626 paired fits)

Mean difference, 95% bootstrap CI over fits. Positive is better for gcos and R^2.

| comparison | scope | d gcos | gcos win rate | d R^2 | d path gcos | d wide gcos |
|---|---|---|---|---|---|---|
| V1 - V0 | all | +0.0151 [+0.0133, +0.0170] | 100% | +0.0070 | +0.037 | +0.037 |
| V1 - V0 | Breast Cancer | +0.0004 | 100% | +0.0004 | +0.005 | +0.005 |
| V1 - V0 | Spambase | +0.0008 | 100% | +0.0008 | +0.009 | +0.008 |
| V1 - V0 | MAGIC | +0.0106 [+0.0099, +0.0113] | 100% | +0.0019 | +0.033 | +0.035 |
| V1 - V0 | Covertype | +0.0471 [+0.0429, +0.0516] | 100% | +0.0244 | +0.100 | +0.096 |
| V2 - V0 | all | +0.0147 [+0.0130, +0.0165] | 100% | +0.0067 | +0.038 | +0.035 |
| V3 - V0 | all | +0.0150 [+0.0132, +0.0169] | 100% | +0.0070 | +0.038 | +0.037 |
| V2 - V1 | all | -0.0004 [-0.0005, -0.0003] | 57% | -0.0003 | | |
| V2 - V1 | MAGIC | +0.0004 | 82% | -0.0001 | | |
| V2 - V1 | Covertype | -0.0020 [-0.0023, -0.0018] | 4% | -0.0011 | | |
| V3 - V1 | all | -0.0001 [-0.00014, -0.00007] | 22% | -0.00003 | | |

(V1/V2/V3 vs V0 and vs linear: `report/tables/surrogate_paired.md`. The V2-V1 and V3-V1 rows were computed from the same per-point files
with the same bootstrap and Wilcoxon procedure; they are not in the generated table.)

- **Gradient training helps, and it helps every single fit.** V1 beats V0 on gcos in 100% of 626 paired fits, at every dataset. The size of the effect scales with how nonlinear the target is: +0.0004 to +0.0008 on the near-linear datasets, +0.011 on MAGIC, +0.047 on Covertype.
- **The three gradient-aware variants are tied.** All |differences| are at most 0.002 gcos, below any threshold I would call meaningful, even where they are statistically detectable (V1 over V2 on Covertype, 0.002).
  The pooled Wilcoxon test for V2 vs V1 is not significant (p = 0.69) because the sign flips by dataset (V2 slightly ahead on MAGIC, behind on Covertype).
- **V3's distribution-matching term does nothing measurable** (-0.0001 gcos vs V1, R^2 identical to 4 decimals) and costs several times V1's per-epoch training time (section 7; no clean absolute timing). This confirms the tuning-stage null result (D53). The V3 definition is my own choice and has not been agreed by the group; if the group wants a distribution-matching variant that could differ from V1, a different definition would have to be chosen and tuned.
- **Linear vs MLP:** V0 beats the linear baseline by +0.25 gcos and +0.25 R^2 pooled, 100% win rate; +0.50 gcos on MAGIC, +0.42 on Covertype.

## 5. Consistency across target checkpoints (macro over datasets)

| surrogate | seed 0 R^2 / gcos | seed 1 | seed 2 |
|---|---|---|---|
| Linear | 0.763 / 0.750 | 0.724 / 0.711 | 0.734 / 0.724 |
| V0 | 0.992 / 0.980 | 0.987 / 0.973 | 0.992 / 0.981 |
| V1 | 0.998 / 0.994 | 0.997 / 0.991 | 0.999 / 0.995 |
| V2 | 0.998 / 0.994 | 0.996 / 0.990 | 0.998 / 0.995 |
| V3 | 0.998 / 0.994 | 0.997 / 0.991 | 0.999 / 0.995 |

The ranking (linear << V0 < V1 ~ V2 ~ V3) is the same for all three independently trained targets, and the V1 minus V0 gain is
0.014, 0.018 and 0.014 gcos. Seeds 1 and 2 use 30 points per dataset instead of 100 and a different point set, so their absolute numbers are noisier than seed 0's. Hyperparameters were tuned on seed 0's validation points only, so seeds 1 and 2 are also a mild check against overfitting the tuning to one checkpoint (no sign of it).

## 6. Failure analysis

- **Gate:** every MLP variant passes the gate on 100% of test points of every dataset (`surrogate_pass_rates.md`). The gate is not a discriminating filter here.
- **Strict gate (R^2 >= 0.95, gcos >= 0.9):** V1/V2/V3 pass on 100% of points. V0 passes on 80% of Covertype points (100% elsewhere), so V0's failures are all on Covertype.
- **Worst points are all Covertype**, for every variant. V0's worst five have gcos 0.866 to 0.874; V1's worst five have 0.960 to 0.963. The same points (e.g. 880, 1548, 1767, 1960) are worst under V1, V2 and V3, so difficulty is a property of the point, not of the loss.
- **What makes a point hard** (Spearman correlation across points, `surrogate_failure_correlates.md`):
  - Covertype: gcos is higher where the target is more linear locally (rho about +0.59 with the linear-fit R^2) and where the target varies more in the cloud (+0.6).
  - MAGIC: gcos is *lower* where the target gradient is steeper (rho -0.70 with mean gradient norm, -0.74 with the logit's spread in the cloud), and higher where the logit at `x0` is large in magnitude (+0.65).
  - These are correlations on 100 points per dataset and one checkpoint, not causal claims, and they differ in sign across datasets, so I would not generalize them.

## 7. Cost

**No trustworthy absolute cost numbers could be obtained on this machine.** The scoring runs shared the laptop with other work (load average
up to 124 on 10 cores), so their `train_seconds` are inflated up to about 20x (V3 mean 926 s per fit) and must not be quoted (D49, D56). A
separate single-worker timing run (`runs/surrogates_timing_clean`, 2 points per dataset, 8 fits per variant) was also not clean: it took 63 min
for 8 tasks, and the same variant's seconds per epoch differ by up to 20x between datasets of similar size (V0: 0.018 s/epoch on Covertype,
0.398 on MAGIC), which can only be scheduling noise (the process ran niced on efficiency cores). What the data do support:

| surrogate | best-case s/epoch (fastest dataset in the timing run) | mean epochs to early stop (scoring runs, 626 fits) | fits that hit the epoch cap |
|---|---|---|---|
| V0 | 0.018 | 278 | 0% |
| V1 | 0.052 | 663 | 6% |
| V2 | 0.038 | 460 | 53% |
| V3 | 0.195 | 455 | 29% |

- **Ordering, robust to the noise:** per epoch, V0 is cheapest, V1 and V2 cost a few times more (second-order autograd through the input gradient), and V3 costs the most (the MMD adds a pairwise-kernel term over each batch pair, roughly 4x V1's per-epoch cost in the best case). Gradient variants also train for more epochs than V0 (V1 663 vs 278 on average), so V1's total cost is a rough multiple of V0's, which I would put at 4x to 10x, not a measured number.
- **Epoch counts are reliable** (they do not depend on machine load): V1 needs about 2.4x V0's epochs, V2 about 1.7x, V3 about 1.6x. V2 and V3 stop earlier mostly because they hit the cap (600 epochs) rather than converge.
- **If cost matters for an RQ1 claim**, re-time on an idle machine with a dedicated core (no other processes, plugged in, not niced), more points, and report seconds per fit. The command is in section 9; only `configs/surrogates_timing_clean.yaml` needs to be run.
- Practical numbers for planning: the whole scoring (386 + 120 + 120 tasks, 5 fits each) took 19 h + 1 h + 9 h of wall time here under heavy load. The 1 h seed-1 run was the least disturbed, and it covered 120 tasks, i.e. about 30 s of wall time per task with 9 workers.

## 8. Caveats and limits

1. **Reduced tuning protocol for V1 to V3** (`SURROGATE_V1_V3.md` 3.0, D47): no lambda refinement, a merged V3 sweep, a 40-point stage 2, and the separate confirmation stage was replaced by these final runs. The gaps between V0 and the gradient variants are 10x larger than the spread between V1/V2/V3 configs, so I do not think this changes any conclusion, but the V1/V2/V3 settings are less thoroughly tuned than V0's.
2. **V1 to V3 selection among a plateau.** Stage 2 found all configurations within 0.0008 gcos, so the frozen settings are tie-breaks (D52), not evidence that they are best.
3. **V3 is my definition.** The group has not agreed it (D41). Treat the V3 rows as "Sobolev + one particular MMD term", not as the project's V3.
4. **Epoch caps differ by variant.** The fits that stopped because of the epoch cap rather than early stopping: V0 0%, V1 6%, V2 53%, V3 29% (V2 97% to 99% on Breast Cancer and Spambase, where gcos is already 1.000 and the loss keeps shrinking at the fourth decimal; 20% on MAGIC; 0% on Covertype). Longer training could move V2 and V3 slightly on the near-linear datasets; it cannot matter for the conclusions there since the metric is saturated.
5. **Teacher gradients are exact** (autograd on the ResNet) and the surrogate is trained on them. If the interpretability experiments use a target where gradients are not available, these V1 to V3 results do not transfer.
6. **One neighborhood scale** (sigma 0.5) and one surrogate architecture; sigma and size ablations belong to RQ3 and are not covered.
7. **One neighborhood and init per point.** The per-point CIs measure variation across points, not across inits or neighborhood resamples.
8. **Seeds 1 and 2 use fewer points** (30 per dataset) and were not saved.
9. **Timing** in the scoring runs is not a cost measurement (section 7, D49).
10. **Out-of-cloud fidelity is lower** (section 2 and 3). Any interpretability experiment that evaluates the surrogate far from `x0` (IG with a zero baseline over the full path, large perturbations, fid+/fid- with removal) should expect weaker agreement with the target than the in-cloud numbers suggest, most of all on Covertype.

## 9. Reproduction

```bash
.venv/bin/python scripts/run_surrogate_ablation.py --config configs/surrogates_final_ck0.yaml   # also ck1, ck2; saves the models for ck0
.venv/bin/python scripts/run_surrogate_ablation.py --config configs/surrogates_timing_clean.yaml  # clean cost timing
.venv/bin/python scripts/analyze_surrogates.py --runs surrogates_final_ck0 surrogates_final_ck1 surrogates_final_ck2 --timing_run surrogates_timing_clean
```

Tuning history (what was tried, what was frozen, why): V0 in `docs/SURROGATE_V0.md`; V1 to V3 in `docs/SURROGATE_V1_V3.md`; every choice in
`docs/DESIGN_DECISIONS.md` (D34 to D55 and the D56 onward added with this report); chronological log in `docs/EXPERIMENT_LOG.md`.
