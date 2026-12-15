# V1, V2, V3 surrogates: definitions, tuning protocol and results

Same setting as `docs/SURROGATE_V0.md` (per-test-point MLP surrogate of the target ResNet's positive-class
logit on a Gaussian neighborhood, sigma 0.5, 4,000 train + 1,000 early-stopping + 5,000 held-out samples).
Only the **loss** changes. Non-interpretability only: this document covers fitting and surrogate fidelity;
no explainer (IG, SmoothGrad) and no fid+/fid- is run here.

Code: `src/surrogates/mlp.py` (`train_surrogate`), tests in `tests/test_surrogate_sobolev.py`.

## 1. Definitions (written before any V1/V2/V3 result was seen)

All variants use the frozen V0 architecture (`configs/surrogate_v0.yaml`: depth 4, width 128, SiLU, weight
decay 1e-4, batch 256) so that V0 vs V1/V2/V3 differs only in the loss. Teacher signals `f(z)` and
`grad f(z)` are computed once per neighborhood sample with autograd (exact, not noisy).

Notation: `f_hat` = teacher logit standardized by the training-sample mean/std; `g_hat` likewise for the
surrogate; `G_f`, `G_g` = input gradients (in the original standardized-feature units); `S2` = mean over
the training samples of `||G_f||^2`.

| variant | loss | normalization |
|---|---|---|
| **V0** | `L_out = mean (g_hat - f_hat)^2` | output in standardized-logit units (1 - R^2 scale) |
| **V1** Sobolev | `L_out + lam * mean ||G_g - G_f||^2 / S2` | gradient term relative to the teacher's gradient energy, so `lam = 1` weighs both terms as fractions of teacher variance (docs/PROJECT_PLAN.md 5.6 normalization) |
| **V2** cosine | `L_out + lam * mean (1 - cos(G_g, G_f))` | scale-free by construction (ignores gradient magnitude) |
| **V3** distribution matching | `V1 loss + mu * MMD^2(sigmoid(g), sigmoid(f))` | biased (V-statistic) MMD^2 between the mini-batch of surrogate and teacher **predicted probabilities**, Gaussian kernel mixture with bandwidths {0.05, 0.1, 0.2, 0.5} |

V3 was an open decision in the plan (docs/PROJECT_PLAN.md, section 11). **Choice made here (needs group agreement):** the
distribution term compares predicted-probability distributions over the neighborhood with MMD, as the plan
suggests, and sits on top of V1 (the Sobolev loss), not V2. Reason for MMD on probabilities: it targets the
class-probability distribution the logit-space terms do not see directly, and it is cheap on a mini-batch.
Reason for building on V1: fixed a priori so the V3 effect is "V1 plus the distribution term". A caveat that
will be tested: the pointwise `L_out` already ties `g(z)` to `f(z)` at each sample, so the distribution term
may add little.

Early stopping and LR scheduling use the **same composite loss** on the 1,000 held-out early-stopping
samples (V0: output MSE, as before), so Sobolev variants are stopped on gradient agreement too.
No gradient clipping and no lambda ramp are used (the teacher gradients are exact autograd values); this
plan's suggestion is not needed unless training is unstable, which will be reported if it is.

## 2. Selection rule (pre-registered)

Tuned on **validation-split** points (20 per dataset, `rng_seed 100`, the same points and neighborhood samples
as the V0 stages, so every result is paired with the V0 frozen config from V0 stage 2).

1. **Score = mean `gcos`** on held-out neighborhood samples, averaged over points within a dataset and then
   equally over the four datasets (same as V0).
2. **Output-fidelity constraint:** a config is eligible only if its mean `R^2` is at least the V0 reference's
   mean `R^2` minus **0.002**. This stops a variant from "winning" by trading away output accuracy.
3. Among eligible configs, those within **0.002** of the best score are tied. Ties go to higher mean
   `R^2`, then shorter training time.
4. `path_*`, `wide_*`, training time and per-dataset results are reported but not used for selection.
5. Stages:
   * **Stage 1:** `lam in {0.01, 0.1, 1, 10, 100}` for V1 and for V2, lr 3e-3, 600 epochs.
   * **Stage 2:** around each stage-1 winner: `lam in {winner/3, winner, winner*3}` x `lr in {3e-3, 1e-2}` x
     `max_epochs in {600, 1200}`.
   * **Stage 3 (V3 only):** `mu in {0.01, 0.1, 1, 10, 100}` on top of the final V1 config.
   * **Stage 4 (confirmation):** the final V0, V1, V2, V3 configs on fresh validation points (`rng_seed 200`)
     and ResNet checkpoint seeds 0, 1, 2. The frozen configs go to `configs/surrogate_v1.yaml`,
     `configs/surrogate_v2.yaml`, `configs/surrogate_v3.yaml`. Only then are they scored once on the test
     points (`docs/SURROGATE_REPORT.md`).
6. Not tuned: architecture, batch size, weight decay, sigma and sample budget (same reasons as V0).

## 3. Results

### 3.0 Deviations from the protocol in section 2 (decided after seeing stage-1 results; recorded here)

Stage 1 took 3.5 hours (12,600 s on a 10-core machine with 4 performance and 6 efficiency cores that was also
under other load), several times my estimate. At that cost the full pre-registered plan would take about 15
hours, so the protocol was **reduced**. The selection rule itself (score, R^2 constraint, tie-break) is unchanged.

| pre-registered | what was done instead | why |
|---|---|---|
| Stage 2: `lam` refinement {w/3, w, 3w} x lr x epochs | `lam` fixed at 10; only lr {3e-3, 1e-2} x max_epochs {600, 1200}, one change at a time | stage 1 showed lam is flat from 1 to 100 (gcos 0.9925 / 0.9928 / 0.9926), so refining it cannot matter |
| Stage 3 (V3 mu sweep) as a separate stage | merged into stage 2; mu in {0.1, 1, 10} (not 0.01 and 100); on V1's stage-1 settings (lam 10, lr 3e-3, 600 epochs) | compute |
| Stage 2 on 20 points per dataset | 10 per dataset (every second point of the same draw, so results stay paired with stage 1) | compute |
| Stage 4: separate confirmation on fresh validation points and ResNet seeds 0, 1, 2 | **dropped**; the final test-point runs on ResNet seeds 0, 1, 2 serve as the cross-seed consistency check | compute; those runs are reported but were not used for selection |

Consequence for the reader: V1/V2/V3 hyperparameters were tuned less thoroughly than V0's (no fresh-point
confirmation before freezing). The gaps are large relative to the noise (see 3.1), which limits the risk, but
the V3 mu choice and the lr/epoch choice rest on 40 validation points.

### 3.1 Stage 1: lambda sweep (`runs/surrogate_tune_stage1/`, 20 validation points per dataset, ResNet seed 0)

Frozen-V0 architecture (depth 4, width 128, SiLU, lr 3e-3, up to 600 epochs). Means over points within a dataset,
then over the four datasets. V0 reference: R^2 0.9890, gcos 0.9749, grad rel err 0.1248.

| config | R^2 | gcos | grad rel err | path gcos | 2x-wide gcos | fits hitting 600-epoch cap |
|---|---|---|---|---|---|---|
| linear (LIME-style ridge) | 0.7397 | 0.7174 | 0.5585 | 0.516 | 0.715 | n/a |
| V0 | 0.9890 | 0.9749 | 0.1248 | 0.874 | 0.913 | 0% |
| V1 lam 0.01 | 0.9915 | 0.9792 | 0.1137 | 0.887 | 0.920 | 8% |
| V1 lam 0.1 | 0.9964 | 0.9893 | 0.0819 | 0.919 | 0.940 | 18% |
| V1 lam 1 | 0.9975 | 0.9925 | 0.0641 | 0.933 | 0.949 | 48% |
| **V1 lam 10 (selected)** | 0.9976 | 0.9928 | 0.0611 | 0.935 | 0.951 | 48% |
| V1 lam 100 | 0.9975 | 0.9926 | 0.0616 | 0.933 | 0.950 | 54% |
| V2 lam 0.01 | 0.9899 | 0.9778 | 0.1191 | 0.886 | 0.917 | 0% |
| V2 lam 0.1 | 0.9953 | 0.9886 | 0.0905 | 0.915 | 0.938 | 10% |
| V2 lam 1 | 0.9970 | 0.9919 | 0.0726 | 0.923 | 0.948 | 29% |
| **V2 lam 10 (selected)** | 0.9971 | 0.9922 | 0.0689 | 0.929 | 0.948 | 51% |
| V2 lam 100 | 0.9967 | 0.9918 | 0.0729 | 0.931 | 0.947 | 57% |

Paired vs V0 (per point, 80 pairs, 95% bootstrap CI): **V1 lam 10 dgcos +0.0179 [+0.0122, +0.0241], dR^2 +0.0086
[+0.0053, +0.0125], dgrad rel err -0.0637 [-0.0770, -0.0514]**; V2 lam 10 dgcos +0.0172 [+0.0118, +0.0233].
All eligible (no config lost output accuracy; every Sobolev variant also *improved* R^2). Per dataset, Breast Cancer
and Spambase are at the ceiling for every variant; the gain is on MAGIC (gcos 0.984 -> 0.997) and above all
**Covertype (0.917 -> 0.975)**. Full tables: `runs/surrogate_tune_stage1/summary.md`, `by_dataset.md`,
`paired_vs_ref.md`, figure `tuning.png`.

Observations: (1) lam saturates around 1 (the normalized gradient term is then comparable to the output term, as intended);
(2) V1 and V2 are nearly indistinguishable (0.9928 vs 0.9922); (3) about half of the lam >= 1 fits stop at the 600-epoch
cap, so convergence may be incomplete, which is why stage 2 tests 1200 epochs and a higher lr;
(4) the linear baseline fails the pre-registered gate on about half the points (R^2 < 0.9 on 50%).

### 3.2 Stage 2: lr, epoch cap and V3 mu (`runs/surrogate_tune_stage2/`, 10 validation points per dataset = 40 points)

Run time 3,095 s. Stage-1 winners (V1/V2 at lam 10, lr 3e-3, 600 epochs) are carried over from stage 1 as the
reference cell (`--include`; the rows are identical to a re-run). V0 reference on these 40 points: R^2 0.9878, gcos 0.9744.

| config | R^2 | gcos | grad rel err | path gcos | 2x-wide gcos | fits at epoch cap |
|---|---|---|---|---|---|---|
| V1 lam 10, lr 3e-3, 600 ep (stage-1 winner) | 0.9973 | 0.9927 | 0.0629 | 0.939 | 0.950 | 50% |
| V1 lr 1e-2, 600 ep | 0.9972 | 0.9925 | 0.0629 | 0.934 | 0.949 | 42% |
| **V1 lr 3e-3, 1200 ep (selected)** | 0.9973 | 0.9927 | 0.0627 | 0.939 | 0.950 | 2% |
| V2 lam 10, lr 3e-3, 600 ep (stage-1 winner) | 0.9966 | 0.9919 | 0.0709 | 0.927 | 0.948 | 50% |
| **V2 lr 1e-2, 600 ep (selected)** | 0.9968 | 0.9921 | 0.0680 | 0.931 | 0.949 | 50% |
| V2 lr 3e-3, 1200 ep | 0.9966 | 0.9920 | 0.0706 | 0.927 | 0.948 | 5% |
| V3 mu 0.1 (on V1 lam 10, lr 3e-3, 600 ep) | 0.9972 | 0.9926 | 0.0632 | 0.939 | 0.950 | 48% |
| V3 mu 1 | 0.9972 | 0.9925 | 0.0633 | 0.937 | 0.949 | 52% |
| **V3 mu 10 (selected)** | 0.9972 | 0.9924 | 0.0643 | 0.941 | 0.950 | 30% |

**Honest reading: this is a plateau.** Every V1/V2/V3 config is within 0.0008 gcos and 0.0007 R^2 of every other, far inside the
noise (paired CIs vs V0 are about +/-0.009 wide). The rule's picks are therefore **tie-breaks, not evidence that one setting is better**.
Specific points:
- **lr and epochs:** more epochs removes the epoch-cap stops (50% -> 2%) with no change in fidelity, so the stage-1 fits were
  already effectively converged for the metrics measured. Training for 1200 epochs was selected by the rule (marginally higher R^2).
  It is the more converged option but takes longer.
- **V3 (MMD): no benefit.** V3 at any mu is indistinguishable from V1 (gcos 0.9924 to 0.9926 vs 0.9927). The MMD term on predicted
  probabilities adds nothing here, as anticipated in section 1 (the pointwise output term already ties `g(z)` to `f(z)`). mu 10 was
  chosen by the tie-break (equal R^2 at 4 decimals, then shorter wall time, which is itself noisy under machine load, D49).
  V3 also costs more per fit (the MMD term over 256-sample batches).
- **Unequal budgets:** V1 is frozen at 1200 epochs, V2 at 600 (lr 1e-2), V3 at 600 (the cell it was tuned in).
  The differences between variants are not explained by budget because all plateau at the same fidelity.

### 3.3 Frozen configurations (all: depth 4, width 128, SiLU, weight decay 1e-4, batch 256; sigma 0.5)

| variant | file | loss | lam | mu | lr | max epochs |
|---|---|---|---|---|---|---|
| V0 | `configs/surrogate_v0.yaml` | output MSE | 0 | 0 | 3e-3 | 600 |
| V1 | `configs/surrogate_v1.yaml` | + relative gradient MSE | 10 | 0 | 3e-3 | 1200 |
| V2 | `configs/surrogate_v2.yaml` | + (1 - cosine) | 10 | 0 | 1e-2 | 600 |
| V3 | `configs/surrogate_v3.yaml` | V1 loss + MMD(probabilities) | 10 | 10 | 3e-3 | 600 |

Next: the frozen configs are scored once on the **test** points (`configs/surrogates_final_ck{0,1,2}.yaml`; results and the saved models in
`docs/SURROGATE_REPORT.md` and `artifacts/surrogates/`).


### 3.4 Final scoring on the test points

Done after freezing; see `docs/SURROGATE_REPORT.md` for the full results (V0 to V3 and the linear baseline, 3 ResNet seeds, robustness, failure analysis, cost)
and `docs/SURROGATE_MODELS.md` for the saved models. In short: V1, V2 and V3 reach gcos 0.994 and R^2 0.998 (macro, seed 0), V0 0.980 and 0.992,
the linear baseline 0.750 and 0.763. The gain over V0 reproduces on test points (+0.0151 gcos, 100% of 626 paired fits) and the V1/V2/V3 plateau
and V3 null result (D53) are confirmed. No tuning decision was changed after seeing these results.
