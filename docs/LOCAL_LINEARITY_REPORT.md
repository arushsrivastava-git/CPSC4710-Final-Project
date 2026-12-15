# Local linearity check: does a linear surrogate fit the trained ResNets?

The project's premise is that a LIME-style **linear** surrogate is too simple for a complex target, so a nonlinear one could do better.
This check tests that premise directly, before any nonlinear surrogate was built: inside Gaussian neighborhoods of test points, how well does a
linear model reproduce each trained ResNet's logit and input gradient? (docs/PROJECT_PLAN.md step 17; D14, D20, D21, D30.)
Code: `scripts/local_linearity_check.py`. Runs: `runs/local_linearity_check/` (ResNet seed 0), `..._seed1/`, `..._seed2/`, each with `summary.md`, `per_point.csv`, `local_linearity.png`.
Configs: `configs/local_linearity_check{,_seed1,_seed2}.yaml`.

## 1. Method

For each dataset, each test point `x0` (100 random test points; all 86 for Breast Cancer), and each sigma in {0.1, 0.25, 0.5, 1.0, 2.0}
(standardized units):

1. Sample a Gaussian neighborhood `z = x0 + sigma * eps` of 5,000 points (fit set) and an **independent** 5,000-point neighborhood (held-out set).
2. Query the target ResNet for its positive-class logit and its input gradient at every point.
3. Fit the linear surrogate (uniform-weight ridge, alpha 0.001, the LIME-style baseline) on the fit set.
4. Score on the held-out set: **R^2** against the target logit, **gradient cosine** (mean cosine between the surrogate's constant gradient and
   the target's gradient at each held-out point), the gradient cosine at `x0` itself, and class agreement (does the surrogate's logit sign match the target's).

A point "fails" when R^2 < 0.9 or gradient cosine < 0.8. These thresholds are tentative and were not tuned (D21).
Low R^2 and cosine mean the target is locally nonlinear, which is what the project needs for the premise to hold.

## 2. Results, ResNet seed 0 (median over test points)

| dataset | sigma | median R^2 (IQR) | median grad cos | grad cos at x0 | class agree | R^2 < 0.9 | cos < 0.8 |
|---|---|---|---|---|---|---|---|
| Breast Cancer | 0.1 | 0.990 (0.987 to 0.991) | 0.999 | 1.000 | 1.000 | 0% | 0% |
| Breast Cancer | 0.25 | 0.990 (0.970 to 0.995) | 0.996 | 1.000 | 1.000 | 0% | 0% |
| Breast Cancer | 0.5 | 0.959 (0.917 to 0.979) | 0.986 | 0.998 | 0.999 | 12% | 0% |
| Breast Cancer | 1.0 | 0.907 (0.884 to 0.932) | 0.961 | 0.989 | 0.965 | 44% | 0% |
| Breast Cancer | 2.0 | 0.909 (0.896 to 0.914) | 0.934 | 0.969 | 0.946 | 27% | 0% |
| Spambase | 0.1 | 0.989 (0.987 to 0.991) | 0.999 | 1.000 | 1.000 | 0% | 0% |
| Spambase | 0.25 | 0.988 (0.976 to 0.996) | 0.995 | 1.000 | 1.000 | 0% | 0% |
| Spambase | 0.5 | 0.956 (0.938 to 0.983) | 0.983 | 0.999 | 0.995 | 0% | 0% |
| Spambase | 1.0 | 0.916 (0.898 to 0.935) | 0.953 | 0.993 | 0.958 | 30% | 0% |
| Spambase | 2.0 | 0.890 (0.879 to 0.900) | 0.916 | 0.973 | 0.933 | 75% | 0% |
| MAGIC | 0.1 | 0.837 (0.570 to 0.961) | 0.870 | 0.996 | 0.992 | 57% | 44% |
| MAGIC | 0.25 | 0.608 (0.457 to 0.805) | 0.587 | 0.911 | 0.870 | 85% | 72% |
| MAGIC | 0.5 | 0.600 (0.484 to 0.691) | 0.486 | 0.697 | 0.772 | 99% | 90% |
| MAGIC | 1.0 | 0.620 (0.488 to 0.685) | 0.488 | 0.365 | 0.810 | 100% | 99% |
| MAGIC | 2.0 | 0.685 (0.584 to 0.717) | 0.530 | -0.036 | 0.841 | 100% | 100% |
| Covertype | 0.1 | 0.887 (0.819 to 0.946) | 0.908 | 0.997 | 0.999 | 53% | 13% |
| Covertype | 0.25 | 0.684 (0.520 to 0.802) | 0.673 | 0.941 | 0.934 | 94% | 76% |
| Covertype | 0.5 | 0.586 (0.407 to 0.681) | 0.526 | 0.765 | 0.847 | 100% | 95% |
| Covertype | 1.0 | 0.587 (0.537 to 0.647) | 0.506 | 0.537 | 0.803 | 100% | 100% |
| Covertype | 2.0 | 0.591 (0.537 to 0.637) | 0.547 | 0.383 | 0.810 | 100% | 100% |

(`runs/local_linearity_check/local_linearity.png` plots R^2 and gradient cosine against sigma.)

## 3. Replication over the three trained ResNets

Range of the per-seed median across seeds 0, 1, 2 (full tables in each run's `summary.md`):

| dataset | sigma | median R^2 | median grad cos | grad cos at x0 | points with R^2 < 0.9 |
|---|---|---|---|---|---|
| Breast Cancer | 0.25 | 0.985 to 0.991 | 0.992 to 0.996 | 1.00 | 0% |
| Breast Cancer | 0.5 | 0.956 to 0.965 | 0.973 to 0.987 | 0.998 | 6% to 16% |
| Spambase | 0.25 | 0.976 to 0.989 | 0.988 to 0.995 | 1.00 | 0% to 2% |
| Spambase | 0.5 | 0.927 to 0.956 | 0.958 to 0.983 | 0.996 to 0.999 | 0% to 29% |
| MAGIC | 0.25 | 0.595 to 0.608 | 0.580 to 0.603 | 0.88 to 0.91 | 84% to 85% |
| MAGIC | 0.5 | 0.564 to 0.600 | 0.468 to 0.486 | 0.55 to 0.70 | 96% to 99% |
| Covertype | 0.25 | 0.682 to 0.716 | 0.664 to 0.711 | 0.92 to 0.95 | 91% to 94% |
| Covertype | 0.5 | 0.560 to 0.590 | 0.494 to 0.536 | 0.71 to 0.79 | 99% to 100% |

The seed-to-seed spread is small relative to the gap between dataset groups. **The conclusion does not depend on which trained ResNet is used.**

## 4. Findings

1. **MAGIC and Covertype: the linear surrogate fits poorly, and this replicates.** At sigma >= 0.25 the median R^2 is about 0.56 to 0.72 and the
   gradient cosine about 0.5 to 0.7; at sigma 0.5, 96% to 100% of points have R^2 < 0.9 and about 90% to 96% have gradient cosine < 0.8.
   Class agreement is only 77% to 85% (seed 0). The premise holds on these datasets.
2. **Breast Cancer and Spambase: the linear surrogate fits well** at sigma <= 0.5 (median R^2 0.93 to 0.99, gradient cosine at least 0.95), and gradient
   cosine never falls below 0.8 for Breast Cancer at any sigma. These datasets are controls, not evidence for the method. They fail only at large sigma
   (Spambase: 75% to 98% of points below R^2 0.9 at sigma 2.0, depending on the seed).
3. **The gradient at `x0` itself is the clearest failure signal on the nonlinear datasets.** On MAGIC the gradient cosine at `x0` drops from 0.99 (sigma 0.1)
   to 0.70 (0.5), 0.37 (1.0) and -0.04 (2.0): a linear fit's slope stops pointing in the target's gradient direction at the point being explained.
   This matters for any explanation built from that slope.
4. **At the smallest sigma (0.1) even MAGIC and Covertype are partly linear** (median R^2 0.82 to 0.92, gradient cosine at `x0` above 0.99); about half of the
   points still fall below R^2 0.9. The headroom for a nonlinear surrogate grows with sigma, saturating by about 0.5 to 1.0.
5. **Choice of sigma = 0.5 for the rest of the project** sits where the nonlinear datasets clearly fail the linear fit (R^2 about 0.6) and the controls still pass.
   It is a choice made for that reason and is one of the factors the proposal wants swept (RQ6; not done).

## 5. Consequences for the project

- **Dataset roles (D20, D30):** MAGIC and Covertype are the main datasets; Breast Cancer and Spambase stay as low-nonlinearity controls. This
  supports adding the two datasets (D16, still needing group agreement) because on the proposal's own two datasets the premise barely holds at moderate sigma.
- **Headroom is about fit, not yet about explanations.** A poor linear fit shows room for a better surrogate, not that the linear surrogate's explanations are worse.
  The explanation-level comparison (baseline report section 6) found that the faithfulness gap between linear and IG is mixed across seeds (D29 corrects an
  earlier claim based on seed 0 alone).
- The same linear surrogate and metrics are reused unchanged as the baseline in the V0 to V3 comparison (`docs/SURROGATE_REPORT.md`), where the linear
  baseline's low R^2 and gradient cosine on MAGIC and Covertype reappear (mean gradient cosine 0.51 and 0.52 at sigma 0.5 on the test points).

## 6. Limits

1. Uniform sample weights for the ridge fit, as the project's own LIME-style baseline (D27); LIME's kernel-weighted fit and K-LASSO feature selection are not used, so this is the "linear surrogate" of this project and not a re-run of the LIME package.
2. 100 random test points per dataset (all 86 for Breast Cancer), and one neighborhood draw per point, so per-point numbers carry sampling noise. Medians and failure fractions over points are stable across the three seeds.
3. The thresholds (R^2 0.9, cosine 0.8) are tentative and not tuned; the fractions of "failing" points depend on them, the medians do not.
4. Gaussian isotropic neighborhoods in standardized units only. Other neighborhood shapes (per-feature empirical scale, nearest neighbors) were not examined, and results near the data boundary or for correlated features may differ.
5. Only the ResNet targets. TabM and the MLP reference were not trained, so the link between target complexity and linear-surrogate failure is shown across datasets, not across architectures.

## 7. Reproduction

```bash
python scripts/local_linearity_check.py --config configs/local_linearity_check.yaml          # seed 0; also _seed1, _seed2
```
