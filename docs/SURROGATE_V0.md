# V0 MLP surrogate: method, ablation protocol and results

V0 = the nonlinear surrogate trained by **output distillation only**: a small MLP `g` is fit per
test point `x0` to the target ResNet's positive-class logit `f` on a Gaussian neighborhood,
`min MSE(g(z), f(z))`. The target's gradients are not used for training (that is V1/V2), only to
*measure* how well `grad g` matches `grad f`. No explainer (IG, SmoothGrad) and no fid+/fid-
has been run on the surrogate; this document covers fitting and surrogate fidelity only.

Code: `src/surrogates/mlp.py` (model, training, fidelity metrics), `scripts/run_surrogate_ablation.py`
(runner), `scripts/analyze_surrogate_ablation.py` (tables and figure), `tests/test_surrogate_mlp.py`.

## 1. Setup shared by every ablation run

| item | value | why |
|---|---|---|
| Target | seed-0 Tabular ResNet of each of the 4 datasets | same checkpoints as the baselines |
| Neighborhood | `z = x0 + sigma * eps`, `eps ~ N(0, I)`, **sigma = 0.5** (standardized units) | the larger of the two sigmas used for the LIME-style baseline; same sampler as everything else |
| Samples per point | 4,000 train + 1,000 early-stopping = **5,000 teacher queries** (same budget as the linear baseline), plus 5,000 independent held-out samples for scoring | fair budget (docs/PROJECT_PLAN.md section 10); fidelity never measured on data used for fitting or stopping |
| Teacher gradients | computed on the held-out samples only, for scoring | V0 does not train on gradients |
| Input/output handling | network sees `(z - x0)/sigma`; output standardized by train mean/std of `f`; both are fixed affine maps inside the module | well-conditioned for every dataset and sigma; `grad g` w.r.t. `z` stays exact (unit-tested) |
| Optimizer | AdamW, batch 256, ReduceLROnPlateau (factor 0.5, patience 10), early stopping (patience 30) on held-out-slice MSE, best weights restored | standard; not ablated |
| Points | **validation-split** points (20 per dataset, `rng_seed` 100) during tuning | the test points stay untouched until the final confirmation |
| Paired design | every config sees exactly the same neighborhood samples and the same init seed per point | differences are due to the config, not sampling noise |

Metrics (all on the 5,000 held-out neighborhood samples unless noted):
`R^2` and RMSE of `g` vs `f`; class agreement `sign g = sign f`; **`gcos`** = mean cosine
between `grad g(z)` and `grad f(z)`; `grel` = mean `||grad g - grad f||` / mean `||grad f||`;
`x0_err` and `gcos_x0` exactly at `x0`; and `path_*` = the same on 50 points of the segment
from the IG reference `x' = 0` to `x0` (where IG would later query the surrogate).

## 2. Selection rule (written before any ablation result was seen)

1. **Score = `gcos`** on held-out neighborhood samples, averaged over points within a dataset and
   then equally over the four datasets. Reason: V0 already optimizes output error directly, and the
   downstream explainers are gradient-based, so gradient agreement is the quantity that can still
   differ between otherwise equally accurate fits.
2. Configs within **0.002** of the best score are tied. Ties go to higher mean `R^2`, then fewer
   parameters.
3. `path_*` metrics, training time and per-dataset results are **reported but not used for selection**
   (path fidelity is expected to be poor for any neighborhood-trained surrogate; see section 5).
4. Stage 1 (one factor at a time from the default) picks the promising levels. Stage 2 is a full grid
   over the top levels of the factors that mattered (to catch interactions). Stage 3 re-fits the stage-2
   winner and the default on fresh validation points and on ResNet seeds 1 and 2 to check the choice
   is not an artifact of the points or the checkpoint. The final surrogate is frozen in
   `configs/surrogate_v0.yaml`; only then is it scored once on the test points.

Ablation axes (docs/PROJECT_PLAN.md section 5.5): depth, width, activation, dropout, weight decay; additionally
learning rate and the epoch cap (stage 1 showed the default hit the cap of 300 epochs on some points).
The sample budget `n` and sigma are deliberately **not** tuned here: `n` is fixed by the fair-budget
rule and sigma is an experimental factor of the main study, not a surrogate hyperparameter.

Default (the reference every stage-1 level is compared with): depth 3, width 64, softplus, dropout 0,
weight decay 1e-4, lr 3e-3, max 300 epochs. Chosen a priori as a small smooth MLP, not tuned.

## 3. Results

**Selected V0 surrogate (frozen in `configs/surrogate_v0.yaml`):** depth 4, width 128, SiLU, dropout 0,
weight decay 1e-4, lr 3e-3, up to 600 epochs (53,217 parameters).

### Stage 1 (one factor at a time, `runs/surrogate_v0_ablation_stage1/`)
Reference default (depth 3, width 64, softplus): R^2 0.9825, gcos 0.9607.
- **Activation:** SiLU (gcos 0.9712) and GELU (0.9704) beat softplus; tanh is equal to softplus; ReLU is clearly worse (0.9318), as expected for a piecewise-linear net.
- **Capacity:** depth 1 and 2 and widths 16 and 32 are worse; depth 4 to 5 and width 128 help slightly; width 256 does not help further.
- **Regularization:** dropout monotonically hurts; weight decay has no effect up to 1e-2 and hurts at 1e-1.
- **Optimization:** lr 1e-3 and 100 epochs underfit; the default hit the 300-epoch cap, so 600 helps slightly.

### Stage 2 (grid over the winners, `runs/surrogate_v0_ablation_stage2/`)
Depth {3,4} x width {64,128} x activation {SiLU,GELU} x lr {3e-3,1e-2}, 600 epochs. Best gcos 0.9749.
Six configs fall in the 0.002 tie band; the rule (higher R^2, then fewer parameters) selects
`depth 4, width 128, silu, lr 3e-3` (R^2 0.9890). **Caveat:** the tie band is wide, so this choice is
effectively a tie-break. `depth 3, width 128, silu` has 31% fewer parameters and gcos 0.9744 and would be a
reasonable cheaper alternative. Width mattered most; depth, lr and SiLU vs GELU mattered little.

### Stage 3 (confirmation on fresh validation points, `runs/surrogate_v0_ablation_stage3_ck{0,1,2}/`)
20 new validation points per dataset (rng_seed 200), ResNet checkpoint seeds 0, 1, 2.

| ResNet seed | default R^2 / gcos | winner R^2 / gcos | paired d(gcos) [95% CI] | below gate (default -> winner) |
|---|---|---|---|---|
| 0 | 0.9858 / 0.9649 | 0.9913 / 0.9785 | +0.0136 [+0.0102, +0.0171] | 0% -> 0% |
| 1 | 0.9823 / 0.9628 | 0.9886 / 0.9754 | +0.0126 [+0.0093, +0.0162] | 5.0% R^2, 1.2% gcos -> 0% |
| 2 | 0.9884 / 0.9707 | 0.9933 / 0.9831 | +0.0124 [+0.0093, +0.0156] | 0% -> 0% |

The winner beats the default on all three checkpoints, with consistent gains and CIs excluding zero. Cost is
about 1.4x training time. By dataset, Breast Cancer and Spambase are already near-perfect (gcos >= 0.998);
the gain is on the nonlinear targets: MAGIC 0.963-0.976 -> 0.985-0.991 and Covertype 0.878-0.918 -> 0.913-0.949.
**Covertype remains the hardest** (gcos about 0.91 to 0.95 even after tuning).

### Caveats
- Tuned at sigma = 0.5 only, on validation points, seed-0 checkpoint for stages 1 and 2.
- One init seed per point.
- Path fidelity (segment x' = 0 -> x0) is still weak (R^2 0.59 to 0.79 in stage 3, lower in stages 1 and 2). It was not used for selection but will matter for IG on the surrogate.
- The frozen surrogate has **not** been scored on the test points yet.
