# Can a Nonlinear Surrogate Model Provide More Faithful Explanations of a White-Box Model?

CPSC 4710 course project — 
Arush Srivastava (Yale University) 
Anay Seth (Yale University)
Lucas Papamitsakis (Yale University)

---

## Table of Contents

1. [Overview](#1-overview)
2. [Motivation and Research Questions](#2-motivation-and-research-questions)
3. [Background](#3-background)
4. [Datasets](#4-datasets)
5. [Method](#5-method)
6. [Evaluation](#6-evaluation)
7. [Experimental Design](#7-experimental-design)
8. [Repository Layout](#8-repository-layout)
9. [Step-by-Step Implementation Plan](#9-step-by-step-implementation-plan)
10. [Risks and Mitigations](#10-risks-and-mitigations)
11. [Open Decisions](#11-open-decisions)
12. [References](#12-references)
13. [Implementation status and documentation](#implementation-status-and-documentation)

---

## 1. Overview

Post-hoc explainability methods such as LIME explain a complicated model by fitting a **simple surrogate** (usually a sparse linear regression) to the model's behavior in a small neighborhood around one input, then reading the surrogate's weights as the explanation. The weakness is that a linear surrogate often cannot match a complicated model even locally, so the explanation can describe the surrogate rather than the model.

This project tests the opposite design:

> Replace the linear surrogate with a more expressive **nonlinear surrogate (an MLP)**, train it so it matches **both the model's outputs and its input gradients** (Sobolev training), and then run **gradient-based explainers** (Integrated Gradients, SmoothGrad) on the surrogate. Do those explanations track the original model's behavior better than (a) a LIME-style linear surrogate and (b) the same explainer applied directly to the original model?

We study this on tabular binary-classification datasets because their features are named and interpretable, which makes feature-level explanations easy to inspect. The proposal named Breast Cancer Wisconsin (Diagnostic) and Spambase; we **added MAGIC Gamma Telescope and a binary version of Covertype** after finding the two proposal datasets are too linear to test the idea (see [§4.1](#41-change-from-the-proposal-added-datasets-and-why)).

The deliverable is an empirical answer to the trade-off between **surrogate complexity, faithfulness, and interpretability**, including the conditions under which a nonlinear surrogate gives a real advantage and the conditions under which it does not.

### Terminology

| Term | Meaning in this project |
|---|---|
| **Target model** (a.k.a. "white-box"/"larger" model) | The trained classifier we want to explain. Trained on the full dataset (Tabular ResNet primary; TabM and a small MLP as secondary/reference). |
| **Surrogate** | A small model trained to imitate the target model **inside a neighborhood** of one test point. |
| **Neighborhood** | A distribution of perturbed points around a test input `x0`. |
| **Distillation** | Training the surrogate on the target's outputs over neighborhood samples. |
| **Sobolev training** | Distillation whose loss also matches the target's input gradients. |
| **Explanation / attribution** | A per-feature importance vector for one prediction. |
| **Fidelity** | How well the surrogate matches the target (outputs and gradients). |
| **Faithfulness** | How well an explanation reflects what actually drives the target's prediction (fid⁺ / fid⁻). |

---

## 2. Motivation and Research Questions

Deep models are accurate but opaque. Explainability methods are only useful if the explanation is *faithful* to the model. LIME-style surrogates trade faithfulness for simplicity. A nonlinear surrogate can capture feature interactions and curvature inside the neighborhood, which may increase faithfulness, but it needs a post-hoc explainer of its own, and that explainer is only trustworthy if the surrogate is itself faithful.

**Primary research question.** Does a sufficiently faithful nonlinear surrogate improve explanation quality over a LIME-style linear surrogate and over explaining the target directly?

**Secondary research questions.**

- **RQ1 (surrogate fidelity).** Does adding gradient matching (Sobolev loss) improve gradient fidelity relative to output-only distillation, and at what cost in output fidelity and compute?
- **RQ2 (explanation faithfulness).** Do IG/SmoothGrad explanations computed on the surrogate score better on fid⁺ and fid⁻ than explanations from the baselines?
- **RQ3 (complexity).** How do surrogate depth, width, and regularization affect fidelity and faithfulness? Is there a point of diminishing returns?
- **RQ4 (dataset effects).** Do conclusions hold across datasets that differ in size, dimensionality and how nonlinear the target is locally? Breast Cancer (569 × 30) and Spambase (4,601 × 57) are near-linear controls; MAGIC (19,020 × 10) and binary Covertype (20,000 × 10 after subsampling) are the strongly nonlinear cases (§4.1).
- **RQ5 (correlated features).** Highly correlated features (e.g. mean radius vs. mean perimeter, r ≈ 0.998) can split attribution mass arbitrarily. Do the methods differ in how they distribute it?
- **RQ6 (explainer/baseline sensitivity).** How sensitive are the results to the IG baseline, neighborhood scale, and gradient noise?

**Success criteria (from the proposal).**

1. The surrogate is high quality within the local region, in **both outputs and gradients**.
2. Surrogate-based explanations achieve better **fid⁺ and fid⁻** than the baselines.

A negative result (the surrogate does not help, or helps only under stated conditions) is an acceptable outcome as long as it is measured carefully.

---

## 3. Background

### 3.1 LIME

For input `x0`, LIME samples perturbations `z` around `x0`, queries the target `f(z)`, weights samples by proximity to `x0`, and fits a sparse linear model `g(z) = w·z + b`. The weights `w` are the explanation. Our **linear baseline** reproduces this on tabular data (see §5.4).

### 3.2 Integrated Gradients (IG)

For a model `F`, input `x`, and baseline `x'`:

```
IG_i(x) = (x_i − x'_i) · ∫₀¹ ∂F(x' + α(x − x')) / ∂x_i dα
```

approximated with a Riemann sum over `m` steps. IG satisfies *completeness*: attributions sum to `F(x) − F(x')`. That property gives us a built-in sanity check (§6.5). IG depends on gradients along a whole path, so surrogate gradient quality over that **path**, not only at `x0`, is what matters.

### 3.3 SmoothGrad

Averages the gradient (or gradient × input) over `n` noisy copies `x + N(0, σ²)`. It reduces gradient noise, which is relevant because Sobolev-trained surrogates can have noisy gradients.

### 3.4 Sobolev Training

Czarnecki et al. (2017) train a student to match a teacher's values **and derivatives**:

```
L = ℓ(f_s(x), f_t(x)) + λ · ℓ(∇ₓ f_s(x), ∇ₓ f_t(x))
```

Because gradient-based explainers consume exactly these derivatives, matching them is the most direct way to make the surrogate's explanation agree with the target's. The cost is computing double backward (second-order) passes, and noisy teacher gradients can destabilize training.

### 3.5 Fidelity vs. faithfulness vs. sensitivity

Following Yeh et al. (2019), explanation quality has more than one axis. We report **fid⁺ / fid⁻** (faithfulness) as the primary metrics and **infidelity and max-sensitivity** as supporting metrics.

---

## 4. Datasets

All four are from the UCI Machine Learning Repository. Breast Cancer comes bundled with scikit-learn (`load_breast_cancer`); the other three are downloaded once into a git-ignored `data/` folder (see `docs/DATA.md` for sources, checksums and label conventions).

| | Breast Cancer Wisconsin (Diagnostic) | Spambase | MAGIC Gamma Telescope | Covertype (binary) |
|---|---|---|---|---|
| Role | proposal dataset (near-linear control) | proposal dataset (near-linear control) | **added** (nonlinear) | **added** (nonlinear) |
| Samples | 569 | 4,601 | 19,020 | 495,141 (two largest classes), 20,000-row subsample used |
| Features | 30 (cell-nucleus measurements) | 57 (word freq., char freq., capital-run-length stats) | 10 (shower-image parameters) | 10 continuous (the 44 one-hot columns are dropped) |
| Classes | benign 62.7% / malignant 37.3% | non-spam 60.6% / spam 39.4% | hadron 35.2% / gamma 64.8% | Lodgepole Pine 57.2% / Spruce-Fir 42.8% |
| Missing values | none | none | none | none |
| Challenge | very small, strongly correlated features | higher dimension, heavy-tailed / sparse features | moderate size, clearly nonlinear | large, clearly nonlinear, subsampled |

### 4.1 Change from the proposal: added datasets, and why

**The proposal named only Breast Cancer and Spambase. We added MAGIC and binary Covertype. This is a deliberate deviation from the proposal, made on evidence, and it should be described as such in the final report.**

*The problem.* The project's premise is that linear LIME-style surrogates are too simple for complicated models, so a nonlinear surrogate should explain them better. That only holds if the target model really is nonlinear near the points being explained. If it is nearly linear there, a linear surrogate already fits it and the method has nothing to improve.

*What we measured* (details in `docs/EXPERIMENT_LOG.md`, data in `runs/`):

1. **Global check.** A plain logistic regression matches or beats our Tabular ResNet on the proposal datasets (Breast Cancer 97.7% vs 94.2%; Spambase 95.1% vs 95.0%), but trails it by about 9 to 10 accuracy points on MAGIC (78.4% vs 87.6%) and Covertype (76.0% vs 85.5%).
2. **Local check (the one that matters).** We fit a LIME-style linear surrogate to the ResNet inside Gaussian neighborhoods of test points. On Breast Cancer and Spambase its median R² against the ResNet's logit is 0.96 or higher up to σ = 0.5. On MAGIC and Covertype it drops to about 0.6 from σ = 0.25 up, the gradient cosine falls to about 0.5, and 90 to 100% of test points fail an R² < 0.9 threshold.

*Conclusion.* On the two proposal datasets the premise largely does not hold at small to moderate neighborhood sizes, so they could not show the method's value even if it works. MAGIC and Covertype give a linear surrogate real room to fail, so they are the **main datasets**; Breast Cancer and Spambase are kept as **controls** where little improvement is expected. Keeping them also lets us test whether the nonlinear surrogate helps *less* when the target is nearly linear, which strengthens the conclusions (RQ4).

*Choices made while adding them (all recorded as design decisions D16 to D19):* Covertype is reduced to its two largest classes, uses only the 10 continuous features (Gaussian perturbations of one-hot columns are off-manifold) and a 20,000-row stratified subsample for speed; the Higgs dataset was considered and skipped (about 2.6 GB).

*Limits of this evidence* (not hidden): one trained ResNet seed in the local check, an untuned ResNet, tentative thresholds (R² 0.9, cosine 0.8), and σ values above about 0.5 that leave the data distribution. A teammate or reviewer may reasonably prefer a different nonlinear dataset or a more complex target; the pipeline accepts new datasets by adding a loader and a config.

*Status:* this change has **not yet been agreed with the other project members (Anay Seth, Lucas Papamitsakis)**; it is flagged as needing their sign-off (decision D16).

**Preprocessing.**

- Stratified train / validation / test split, with a fixed seed. The test set is used for explanation evaluation only; the validation set is used for target-model selection.
- Standardize features with **mean and std computed on the training split only**.
- Spambase's heavy-tailed features (e.g. capital-run-length) may be log-transformed *before* standardization. Decide once, apply to both target and surrogates, and document it.
- Keep a mapping from feature index to feature name so explanations can be read.

**Exploratory data analysis (to run before modeling).** Class balance, per-feature distributions, pairwise relationships, correlation matrices, and the list of near-duplicate feature pairs (|r| > 0.95). The correlated-pairs list is reused in the RQ5 analysis.

---

## 5. Method

### 5.1 Pipeline

```
 data ──► train target model f ──► pick test point x0
                                      │
                       sample neighborhood N(x0)
                                      │
            ┌─────────────────────────┼──────────────────────────┐
            ▼                         ▼                          ▼
   (A) IG/SmoothGrad on f     (B) LIME-style linear      (C) distill MLP surrogate g
       (direct baseline)          surrogate → weights        (output-only OR Sobolev)
                                                                  │
                                                      IG/SmoothGrad on g
            └─────────────────────────┬──────────────────────────┘
                                      ▼
              surrogate-fidelity gate ─► fid⁺/fid⁻ vs. target f ─► compare
```

### 5.2 Target models

Neural classifiers that are differentiable end to end, so that the "direct" baseline (IG on `f`) is well defined and Sobolev training has a gradient to match:

- **Tabular ResNet** (primary)
- **TabM** (secondary; include only if it is smooth and differentiable w.r.t. the raw inputs, e.g. no non-differentiable feature-embedding step)
- **MLP** (small reference target, see below)

**Why Tabular ResNet is the primary target.** The whole premise of the project is simplifying explanations of *over-complex* models. If the target is simple (e.g. a small MLP that is nearly linear in a local neighborhood), a linear LIME-style surrogate already fits it well and a nonlinear surrogate has nothing to improve on, so the method would not matter. The target therefore has to be genuinely complex: Tabular ResNet's deeper residual structure with skip connections and normalization gives strongly nonlinear local behavior and feature interactions.

**Complexity check (do this before any surrogate work).** For a sample of test points, fit the linear baseline and record its local R² / gradient cosine against the target. If the linear surrogate already fits almost perfectly, the target is not complex enough to motivate the project; increase depth/width of the ResNet or the neighborhood scale σ. The same check should show a visible gap between the linear surrogate and the target, which is the room the nonlinear surrogate is meant to fill.

**Role of the plain MLP.** A small MLP target is kept only as a low-complexity reference: it lets us show that the nonlinear surrogate's advantage grows with target complexity (RQ3-style evidence), and it is a cheap target for debugging the pipeline. It is not the main result.

The target outputs a **logit** (or probability for the positive class). Decide once which scalar is being explained and matched. Recommended: the **positive-class logit**, since probabilities saturate and make gradients vanish near confident predictions.

Each target is tuned on the validation set, trained with several seeds, and reported with test accuracy / AUC. A target that is not accurate is not worth explaining.

### 5.3 Neighborhoods

For a test point `x0` (in standardized space), define the neighborhood as Gaussian perturbations:

```
z = x0 + σ · ε,   ε ~ N(0, I)    (σ in standardized units; swept, e.g. {0.1, 0.25, 0.5, 1.0})
```

Variants worth considering: perturb with per-feature empirical std, or sample from the training data's k nearest neighbors. Whichever is chosen, **the same neighborhood distribution is used for distillation, LIME-style fitting, and evaluation**, otherwise comparisons are not apples to apples. Use separate train / held-out neighborhood samples for the surrogate (held-out samples are used to measure fidelity).

Sample count `n` per neighborhood (e.g. 2,000–10,000) is a hyperparameter; the surrogate gets more data than LIME's customary 5,000 only if we are explicit about it in the comparison (see §10, "unfair budget").

### 5.4 Baselines

1. **Direct baseline.** IG (and SmoothGrad) applied to the target `f` at `x0`. This is the explanation we ask the surrogate to improve on.
2. **LIME-style linear surrogate.** Fit a proximity-weighted ridge/linear regression `g_lin` to `f` on the neighborhood; the explanation is `w ⊙ (x0 − x')` or simply `w`, chosen so that it is on the same scale as the attributions it is compared against. We implement this ourselves (rather than using the `lime` package) so it shares the exact neighborhood, scaling, and kernel with our surrogate. Optionally cross-check against the `lime` package.
3. **(Optional)** Random-attribution and gradient × input baselines as sanity lower bounds.

### 5.5 Nonlinear surrogate

A small MLP `g_θ: ℝᵈ → ℝ` fit on the neighborhood.

- Smooth activations (**softplus / GELU / tanh**), not ReLU. ReLU networks are piecewise linear, so their second derivatives are zero and gradient matching is poorly behaved.
- Ablation axes: number of layers, hidden width, weight decay / dropout, activation.
- Train on `(z, f(z), ∇f(z))` triples; early-stop on held-out neighborhood samples.

### 5.6 Training objectives (the "training variations")

| Variant | Loss |
|---|---|
| **V0: output distillation** | `MSE(g(z), f(z))` on logits |
| **V1: Sobolev** | `MSE(g(z), f(z)) + λ·MSE(∇g(z), ∇f(z))` |
| **V2: Sobolev, cosine gradient term** | `MSE(g, f) + λ·(1 − cos(∇g, ∇f))` (insensitive to gradient magnitude) |
| **V3: distribution-matching terms** | additional term(s) comparing output distributions over the neighborhood (e.g. MMD / KL on predicted probabilities). **Not yet decided**, see §11. |

Sweep `λ` (e.g. {0.01, 0.1, 1, 10}); gradient and output losses can differ by orders of magnitude, so consider normalizing each term by its teacher-side variance.

Teacher gradients `∇f(z)` are computed once per neighborhood sample with autograd and cached.

### 5.7 Explainers (the "explanation variations")

- Integrated Gradients (required)
- SmoothGrad (required)
- Optionally non-gradient methods (e.g. permutation / KernelSHAP-style) on the surrogate

Each is run on the target (direct baseline) and on each surrogate. Required choices to fix and report: IG baseline `x'` (zeros in standardized space = the training mean; also try the training-set median and a mean of the opposite class), IG step count `m` (≥ 50, check completeness error), SmoothGrad `n` and `σ`.

---

## 6. Evaluation

Evaluation is staged: a surrogate that fails the fidelity gate is **not** used for downstream faithfulness claims.

### 6.1 Stage 1 — Surrogate fidelity (gate)

Measured on **held-out** neighborhood samples (and along the IG path from `x'` to `x0`):

- **Output fidelity:** MSE / R² between `g(z)` and `f(z)`; agreement of predicted class.
- **Gradient fidelity:** mean cosine similarity between `∇g(z)` and `∇f(z)`; relative L2 error of gradients.
- **Local-only vs. path fidelity:** fidelity at `x0` can be high while the path to the baseline is poor. Report both.

A pre-registered threshold (e.g. R² ≥ 0.9 and mean gradient cosine ≥ 0.8; tune after seeing the pilot) decides whether a surrogate "passes". Report the pass rate per configuration.

### 6.2 Stage 2 — Explanation faithfulness (fid⁺ / fid⁻)

Given an attribution vector and a target model `f`, with `k` the number of features kept or removed:

- **fid⁺ (necessity / comprehensiveness):** drop in `f`'s output when the top-`k` attributed features are **removed** (replaced by baseline values). Larger is better.
- **fid⁻ (sufficiency):** drop in `f`'s output when **only** the top-`k` features are **kept** (all others set to baseline). Smaller is better.

Note on sign convention: the proposal says the surrogate explanations should have "better" fid⁺ and fid⁻. Under the definitions above, better means **higher fid⁺ and lower fid⁻**. Fix the convention in code and in the report. Always evaluate the effect on **the target `f`**, never on the surrogate, since the question is faithfulness to the original model.

Report as curves over `k` and summarized by area under the curve. The deletion/insertion curves are the visualization of the same quantity.

### 6.3 Stage 3 — Agreement with baseline expectations

A diagnostic rather than a score: rank correlation (Spearman/Kendall), top-`k` overlap, and sign agreement between surrogate-based explanations and (a) direct-baseline explanations, (b) LIME-style explanations. This tells us whether a change in faithfulness comes with a change in the explanation itself, and guards against the case where all gradient methods do badly on a hard point (so "winning" is uninformative).

### 6.4 Supporting metrics (Yeh et al., 2019)

- **Infidelity:** `E_I[(Iᵀ·Φ − (f(x) − f(x − I)))²]` over random perturbations `I`.
- **Max-sensitivity:** worst-case change in the explanation under small input perturbations.

### 6.5 Sanity checks

- IG **completeness**: `Σ IG_i ≈ F(x) − F(x')`; report the error for both `f` and `g`.
- Randomization test: explanations from a randomly re-initialized target should score poorly.
- Seed stability: variance of every metric across seeds.

### 6.6 Statistics

Evaluate on many test points (e.g. all test points on Breast Cancer, a few hundred sampled on Spambase), repeat across seeds, report **mean ± 95% CI** (bootstrap), and use paired tests (Wilcoxon signed-rank) when comparing methods on the same test points.

### 6.7 Visualizations

- Side-by-side attribution maps (bar charts per feature) for the baselines and each surrogate variation.
- Side-by-side deletion and insertion curves.
- 2-D embeddings (PCA / UMAP) of neighborhood samples colored by `|g(z) − f(z)|`, showing where the surrogate disagrees with the target.
- Fidelity vs. complexity (depth/width) and fidelity vs. `λ` plots.
- Attribution heatmaps over test points for correlated feature pairs (RQ5).

---

## 7. Experimental Design

**Main grid (per dataset).**

| Factor | Levels |
|---|---|
| Target model | Tabular ResNet (primary), TabM, MLP (low-complexity reference) |
| Neighborhood σ | 0.1, 0.25, 0.5, 1.0 |
| Surrogate | LIME-style linear; MLP × {V0, V1, V2, (V3)} |
| Surrogate size | depth {1, 2, 3} × width {32, 64, 128}; with/without weight decay |
| `λ` | 0.01, 0.1, 1, 10 |
| Explainer | IG, SmoothGrad (× IG baseline choice) |
| Seeds | ≥ 3 |

This is too large to run fully crossed. Plan: run the **full pipeline on the primary target (Tabular ResNet), σ = 0.5, one surrogate size** first; then ablate **one factor at a time** from that default; run the other targets on the default only. Record every run's config and metrics in a results table (CSV/Parquet) so the analysis is reproducible.

**Ablation questions** map to the RQs: V0 vs. V1 (RQ1), size sweeps (RQ3), dataset comparison (RQ4), correlated-feature analysis (RQ5), σ / baseline / `n` sweeps (RQ6).

---

## 8. Repository Layout

Current repository layout:

```
.
├── README.md
├── requirements.txt
├── configs/                  # YAML configs: targets, baselines, surrogates, explainers
├── data/                     # raw datasets (git-ignored; sources & checksums in docs/DATA.md)
├── artifacts/                # saved per-point V0–V3 surrogate checkpoints (git-ignored)
├── docs/                     # design decisions, experiment log, and stage reports
├── runs/                     # per-run configs, env snapshots, metrics, target checkpoints
├── src/
│   ├── data/                 # loading, splitting, scaling
│   ├── models/               # Tabular ResNet target
│   ├── training/             # target training loop
│   ├── neighborhoods.py      # Gaussian sampling + batched teacher signals
│   ├── surrogates/           # linear (LIME-style), MLP (V0–V3), and store loader
│   ├── explainers/           # IG, SmoothGrad, gradient × input
│   ├── metrics/              # fid+/fid−, infidelity, agreement, bootstrap/Holm stats
│   └── utils/                # seeding, config hashing, run-record I/O
├── scripts/                  # train_target, local_linearity_check, baselines, surrogate runners & analysis
├── tests/                    # unit tests (pytest)
└── report/                   # baseline report, final report, generated tables & figures
```

---

## 9. Step-by-Step Implementation Plan

Phases are ordered by dependency. Each step lists the **deliverable** and a **done-when** check. Do not start a phase until the previous phase's checks pass.

### Phase 0 — Environment and repo setup

1. **Create the environment.** Python ≥ 3.10; PyTorch, NumPy, pandas, scikit-learn, matplotlib/seaborn, PyYAML, tqdm, pytest. Add Captum (optional; for cross-checking our own IG/SmoothGrad), `lime` (optional cross-check), UMAP, and a TabM/Tabular-ResNet implementation (e.g. the `rtdl` / `tabm` packages, or a minimal re-implementation).
   *Done when:* `pip install -r requirements.txt` works from scratch and `pytest` runs (even with zero tests).
2. **Create the layout from §8**, a `.gitignore` (data, results, caches, checkpoints), and a seeding utility that sets Python/NumPy/PyTorch seeds.
3. **Config system.** One YAML per experiment; a loader that validates keys. Every script takes `--config` and writes the resolved config next to its outputs.
   *Done when:* a dummy script reads a config and writes it to `results/<run_id>/config.yaml`.

### Phase 1 — Data and EDA

4. **Loaders** for Breast Cancer (sklearn) and Spambase (UCI/OpenML), returning `X`, `y`, `feature_names`.
5. **Splitting + scaling.** Stratified train/val/test with fixed seed; `StandardScaler` fit on train only; save the scaler and the splits' indices.
   *Done when:* a test confirms no test statistics leaked into the scaler and class ratios are preserved in each split.
6. **EDA notebook.** Class balance, distributions, correlation matrices, near-duplicate pair list (|r| > 0.95), and the Spambase skew analysis, which decides whether to log-transform (decision §4).
   *Done when:* figures saved to `results/eda/`, and the preprocessing decision is written into the config.

### Phase 2 — Target models

7. **Implement target architectures**: Tabular ResNet (primary), TabM, and a small MLP reference, each exposing `forward(x) → logit` and fully differentiable w.r.t. `x`.
8. **Train + tune** each on both datasets with a small validation-set search (width, depth, dropout, weight decay, lr), early stopping, ≥ 3 seeds. Save checkpoints and test accuracy / AUC.
   *Done when:* every target reaches sensible accuracy (guide: it should beat a logistic-regression reference on the nonlinear datasets; see `docs/EXPERIMENT_LOG.md`) and the numbers are logged in a table.
9. **Gradient sanity.** Verify `∇ₓ f` against finite differences on random inputs (a unit test).
   *Done when:* relative error ≲ 1e-3 in float64.
10. **Choose the explained scalar** (positive-class logit recommended) and record it in the config.

### Phase 3 — Neighborhoods and teacher signals

11. **Neighborhood sampler** `sample_neighborhood(x0, sigma, n, rng)` supporting Gaussian-isotropic first; leave hooks for per-feature-std and kNN variants.
12. **Teacher data builder.** For each `(x0, σ)`: sample `n` train points and `n_heldout` held-out points, compute `f(z)` and `∇f(z)` in one batched autograd call, and cache as tensors.
    *Done when:* a test shows shapes `(n, d)`, `(n,)`, `(n, d)`, deterministic under a fixed seed.
13. **Proximity kernel** (exponential kernel on distance to `x0`) used identically by LIME-style fitting and, optionally, as sample weights in distillation.

### Phase 4 — Baselines

14. **IG implementation.** Batched Riemann-sum IG over `m` steps for any differentiable scalar-output model; configurable baseline `x'`.
    *Done when:* completeness error `|ΣIG − (F(x) − F(x'))|` is small (< 1e-2 of the output range for `m = 100`), and results match Captum on a few inputs.
15. **SmoothGrad implementation** (gradient and gradient × input variants), with configurable `n` and `σ`.
16. **LIME-style linear surrogate.** Weighted ridge regression on the neighborhood (optionally sparse via K-LASSO feature selection); output weights as the attribution, plus its own R² for the gate. Cross-check qualitatively against the `lime` package on a handful of points.
17. **Direct baseline wrapper**: IG/SmoothGrad on the target `f` itself.
    *Done when:* all three baseline explainers produce an attribution vector of shape `(d,)` for any `(f, x0)`, with tests.
    *Complexity check (gate for the rest of the project):* using the linear baseline from step 16, measure local R² and gradient cosine against the Tabular ResNet on a sample of test points (§5.2). If the linear surrogate already fits nearly perfectly, make the target more complex or increase σ before continuing.

### Phase 5 — Nonlinear surrogate and Sobolev training

18. **Surrogate MLP** with configurable depth/width/activation (smooth activations), weight decay/dropout.
19. **Training loop for V0** (output-only), with held-out early stopping and logging of output and gradient fidelity per epoch. This is the first working end-to-end surrogate.
    *Done when:* on one test point the surrogate reaches high output R² on held-out samples.
20. **V1 Sobolev loss.** Use `torch.autograd.grad(..., create_graph=True)` so the gradient term can be backpropagated. Normalize terms by teacher variance; implement `λ` as a config value. Add gradient clipping and an optional `λ` warm-up/ramp to handle noisy teacher gradients.
    *Done when:* gradient cosine similarity on held-out samples is higher than V0 on the same point; unit test checks the Sobolev loss is differentiable and equals zero when `g = f`.
21. **V2 cosine-gradient loss**, and a placeholder interface for V3 distribution-matching terms (implemented once §11 is decided).
22. **Surrogate fidelity metrics** (§6.1) including path fidelity along the IG path, and the pass/fail gate.
23. **Pilot sweep** on a handful of test points to pick sane defaults for `n`, learning rate, epochs, `λ`, and the gate thresholds. Freeze these defaults in `configs/` *before* the full evaluation so they are not tuned on the evaluation results.

### Phase 6 — Faithfulness evaluation

24. **fid⁺ / fid⁻.** Given `(f, x0, attribution, baseline, k)`, compute both and return curves over `k = 1..d`; implement the sign convention from §6.2 and document it in the docstring.
    *Done when:* tests pass on a toy model where the true important features are known (a linear model with known weights: ground-truth ranking gives optimal fid⁺/fid⁻; a random ranking is worse).
25. **Infidelity and max-sensitivity** (Yeh et al.), plus rank-agreement metrics (Spearman, Kendall, top-`k` overlap, sign agreement).
26. **Sanity checks**: IG completeness for `f` and `g`; a randomized-model test; a seed-stability test.
27. **Orchestrator** `evaluate.py`: for each test point → build neighborhood → fit LIME-style + each surrogate → gate on fidelity → explain with each method → score everything → append one row per `(test point, method)` to a results table with the full config hash.
    *Done when:* a single end-to-end run on Breast Cancer / Tabular ResNet target completes and writes a results file.

### Phase 7 — Experiments

28. **Main runs** on MAGIC and binary Covertype (the nonlinear datasets, §4.1), Tabular ResNet target, default settings, a few hundred sampled test points each, ≥ 3 seeds.
29. **Control runs** on Breast Cancer (all test points) and Spambase (sampled subset), same settings, to check the method does not help much when the target is nearly linear.
30. **Ablations**, one factor at a time from the defaults: training variant (V0/V1/V2/V3), `λ`, surrogate depth/width/regularization, σ, `n`, IG baseline, explainer (IG vs. SmoothGrad), target architecture.
31. **Correlated-feature study (RQ5).** Using the near-duplicate pairs from EDA, measure how each method splits attribution between correlated features and how stable that split is across seeds and σ.
32. **Failure analysis.** Inspect points where the surrogate fails the gate or loses to the baselines; use the embedding plots (§6.7) to see where the neighborhood disagrees.

### Phase 8 — Analysis, figures, and report

33. **Aggregate** results: mean ± 95% bootstrap CI per method, paired Wilcoxon tests against each baseline, and effect sizes.
34. **Figures**: attribution maps, deletion/insertion curves, embedding disagreement plots, fidelity-vs-complexity, fidelity-vs-λ, and the correlated-feature heatmaps (§6.7).
35. **Answer each research question** (§2) with a number and a figure, stating where the nonlinear surrogate helps, where it doesn't, and the compute cost of Sobolev training.
36. **Write-up**: problem, relevance, datasets, method, metrics, results, limitations (small Breast Cancer sample size, one neighborhood family, tabular only, local-only claims), and future work.
37. **Reproducibility pass**: a one-command script (or Makefile) that regenerates every figure and table from configs and seeds; pin dependency versions; record hardware and wall-clock for Sobolev vs. V0.

### Cross-cutting engineering rules

- **Seed everything**, log the seed in every result row.
- **Never evaluate on the training neighborhood**; fidelity is always on held-out samples.
- **Use float64** for gradient checks and completeness tests; float32 for bulk runs.
- **Test first on a toy problem** (a known analytic function, or a linear target) before trusting any metric.
- **One config = one run**; results tables must carry the config hash.
- **Do not tune on the final evaluation points**; use the pilot (step 23) for hyperparameters.

---

## 10. Risks and Mitigations

| Risk | Why it matters | Mitigation |
|---|---|---|
| Sobolev training is slow (second-order autograd) | Per-test-point training × many test points × many configs | Small surrogates; batch neighborhoods; cap epochs; run Sobolev on a subset for ablations; report cost honestly |
| Noisy teacher gradients | Gradient term can destabilize training | Normalize loss terms; gradient clipping; λ ramp; SmoothGrad-style smoothed teacher gradients as an option |
| ReLU target models have piecewise-constant gradients | Gradients are poor teachers | Prefer smooth activations in targets, or smooth the teacher |
| High output fidelity but poor gradient fidelity | IG would be wrong despite a "good" surrogate | Gate on both; also measure path fidelity |
| Unfair compute/sample budget between methods | A surrogate that sees more samples or tuning looks better by construction | Fix `n`, the neighborhood, and the tuning budget across methods; report cost |
| Surrogate "wins" only because all methods are bad on hard points | Uninformative comparison | Agreement metrics (§6.3), randomized-model and sanity checks |
| Correlated features split attribution arbitrarily | Rankings differ without either being wrong | Report explicitly (RQ5); also evaluate grouped-feature removal for near-duplicates |
| fid⁺/fid⁻ depend on how "removal" is defined | Baseline replacement creates off-manifold inputs | Use the same baseline everywhere; check a second baseline choice |
| Small Breast Cancer dataset | High variance | Seeds + CIs; k-fold over splits if needed |
| Results are local-only | Claims about the global model would be unjustified | State this limitation; evaluate many test points |

---

## 11. Open Decisions

These were left open in the proposal and need a group decision early:

1. **Distribution-comparison loss terms (V3).** Which term(s), if any, e.g. MMD, KL on predicted probabilities, or Wasserstein on outputs. Default: skip V3 until V0/V1/V2 results are in.
2. **Explained scalar.** Positive-class logit (recommended) vs. probability.
3. **Neighborhood family.** Isotropic Gaussian (default) vs. per-feature-std vs. kNN-from-training-data.
4. **Sparse LIME or ridge.** K-LASSO feature selection or plain ridge for the linear baseline.
5. **IG baseline.** Training mean (default) vs. median vs. class-conditional.
6. **Spambase preprocessing.** Whether to log-transform heavy-tailed features.
7. **Non-gradient explainers** (e.g. KernelSHAP) as an extra comparison: in scope or not.
8. **Which targets are mandatory** if time is short (Tabular ResNet is mandatory as the primary target; TabM and the MLP reference are extensions).

---

## 12. References

1. Czarnecki, Osindero, Jaderberg, Świrszcz, Pascanu (2017). *Sobolev Training for Neural Networks.* NeurIPS.
2. Tsay (2021). *Sobolev trained neural network surrogate models for optimization.* Computers & Chemical Engineering 153:107419.
3. Ribeiro, Singh, Guestrin (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier* (LIME). KDD.
4. Sundararajan, Taly, Yan (2017). *Axiomatic Attribution for Deep Networks* (Integrated Gradients). ICML.
5. Yeh, Hsieh, Suggala, Inouye, Ravikumar (2019). *On the (In)fidelity and Sensitivity of Explanations.* NeurIPS.
6. Smilkov, Thorat, Kim, Viégas, Wattenberg (2017). *SmoothGrad: removing noise by adding noise.*

---

## Implementation status and documentation

Work completed so far (plan steps 1 to 5, 7, 8 partially, 9 to 29, 31 to 35 partially):

| Area | Where | Status |
|---|---|---|
| Environment, requirements, seeding, config hashing, run records | `requirements.txt`, `src/utils/repro.py`, `docs/ENVIRONMENT.md` | done |
| Data loading, stratified splits, train-only scaling | `src/data/datasets.py`, `docs/DATA.md` | done (all four datasets) |
| Tabular ResNet target | `src/models/tab_resnet.py` | done |
| Training + checkpoint storage | `src/training/train_target.py`, `scripts/train_target.py` | done |
| Trained target, Breast Cancer | `runs/target_breast_cancer_resnet/` | done (3 seeds, test acc 94.2%, AUC 0.988) |
| Trained target, Spambase | `runs/target_spambase_resnet/` | done (3 seeds, test acc 95.0%, AUC 0.982) |
| Trained target, MAGIC | `runs/target_magic_resnet/` | done (3 seeds, test acc 87.6%, AUC 0.932) |
| Trained target, binary Covertype | `runs/target_covtype_binary_resnet/` | done (3 seeds, test acc 85.5%, AUC 0.930) |
| Logistic-regression reference | `scripts/reference_logreg.py`, `runs/reference_logreg/` | done: linear matches the ResNet on Breast Cancer and Spambase, but trails by about 9 to 10 points on MAGIC and Covertype (D15, D16) |
| Hyperparameter search | | **skipped** (fixed architecture, see D9) |
| Complexity check (local linear surrogate vs ResNet) | `scripts/local_linearity_check.py`, `runs/local_linearity_check/` | done: linear fits MAGIC and Covertype poorly (R^2 about 0.6), Breast Cancer and Spambase well (D20) |
| Neighborhood sampler, teacher signals, linear surrogate | `src/neighborhoods.py`, `src/surrogates/linear.py` | done, tested |
| IG, SmoothGrad, gradient x input, fid+/fid-, infidelity/agreement metrics | `src/explainers/gradient.py`, `src/metrics/faithfulness.py`, `src/metrics/explanation_metrics.py` | done, tested (IG completeness verified) |
| Baselines scored on all four datasets (3 ResNet seeds) | `scripts/run_baselines.py`, `runs/baselines*/` | done. **Corrected:** the linear surrogate fits MAGIC and Covertype poorly (replicated), but its fid+/fid- gap to IG is small and not stable across seeds; rank agreement with IG drops (see report) |
| Baseline report (all proposal metrics and visualizations, plus extras) | `report/BASELINE_REPORT.md`, `report/figures/`, `report/tables/`, built by `scripts/analyze_baselines.py` and `scripts/build_report.py` | done |
| Nonlinear surrogate V0 (output distillation), tuned | `src/surrogates/mlp.py`, `configs/surrogate_v0.yaml`, `docs/SURROGATE_V0.md` | done; scored on test points in `docs/SURROGATE_REPORT.md` |
| Sobolev V1, cosine-gradient V2, distribution-matching V3: implemented, tuned, frozen | `docs/SURROGATE_V1_V3.md`, `configs/surrogate_v{1,2,3}.yaml` | done; scored on test points in `docs/SURROGATE_REPORT.md`. V3 definition is a proposal needing group agreement (D41) |
| Final V0 to V3 surrogate fidelity report and saved per-point models | `docs/SURROGATE_REPORT.md`, `docs/SURROGATE_MODELS.md`, `artifacts/surrogates/` (git-ignored, 326 MB) | done: all four variants scored on test points, 3 ResNet seeds; models saved for seed 0 (4 datasets x 86-100 points x V0-V3). V1/V2/V3 tied and beat V0 by +0.015 gcos (+0.047 on Covertype); V3's MMD term gives no benefit |
| Surrogate explainers (IG, SmoothGrad, SG×input, Grad×input on V0–V3) | `scripts/run_surrogate_explainers.py`, `configs/surrogate_explainers.yaml`, `runs/surrogate_explainers/` | done (seed 0, sigma 0.5, all 1,544 saved surrogates scored against target ResNet) |
| Surrogate explainer analysis & report (fid+/fid-, infidelity, sensitivity, RQ5, path-fidelity link) | `scripts/analyze_surrogate_explainers.py`, `docs/SURROGATE_EXPLAINERS_REPORT.md`, `report/tables/surrogate_exp_*`, `report/figures/surrogate_exp_fig*` | done: `V1 IG` cuts MAGIC infidelity 4x vs LIME-linear (11.98 vs 49.56), raises input-free rank agreement (0.58 -> 0.91 MAGIC, 0.42 -> 0.75 Covertype), improves MAGIC fid- over V0 (0.54 vs 0.72) and LIME-linear (0.94), and preserves correlated-pair ordering (~3% flips vs 8.5–20%); matches rather than beats Direct IG |
| Exploratory Data Analysis (EDA, step 6) | `scripts/run_eda.py`, `docs/EDA_REPORT.md`, `report/tables/eda_*`, `report/figures/eda_fig*` | done: validates Spambase `log1p` (D8: halves skew, +2.3% LR acc), split balance, and 24 correlated feature pairs (`\|r\| >= 0.90`) |
| Covertype IG-path diagnosis & path-augmented fix | `scripts/test_covertype_path_fix.py`, `docs/COVERTYPE_PATH_DIAGNOSIS.md`, `report/tables/covertype_path_*`, `report/figures/covertype_path_fix.png` | done: staying in the `sigma*sqrt(d)` ball erases the V1 vs Direct IG gap (2.07 vs 2.06); splitting 20% of the 4k budget along the IG path (`V1+path`) lifts `path_gcos` `0.657 -> 0.997`, cuts `\|Δ total effect\|` `2.48 -> 0.01`, matches `Direct IG` infidelity (`9.47` vs `9.45`), and lifts input-free Spearman `0.729 -> 0.995` |
| Clean idle-machine cost timing | `configs/surrogates_timing_clean.yaml`, `runs/surrogates_timing_clean/`, `report/tables/surrogate_cost.md` | done (median s/fit: V0 3.12 s, V1 17.05 s [5.5x], V2 12.77 s, V3 37.47 s; macOS E-core scheduling spikes still inflate means on some fits) |
| Extended studies (Option 2): 3-seed replication, ReLU/Small-MLP contrast, `sigma`/size ablation, `lime` cross-check | `docs/OPTION2_REPORT.md`, `scripts/run_multiseed_explainers.py`, `scripts/run_target_arch_contrast.py`, `scripts/run_sigma_size_and_lime.py`, `report/figures/option2_fig*` | done: MAGIC infidelity & MAGIC/Covertype rank alignment replicate across all 3 ResNet seeds (300 pts, `p <= 1.5e-08`); `V1 IG` beats `Direct IG` on `fid-` for ReLU ResNet; `sigma=0.5, d4xw128` is optimal; uniform ridge matches proximity-weighted ridge (`Spearman >= 0.985`) |
| Target models and linear reference report | `docs/TARGET_MODELS_REPORT.md` | done (accuracy per seed, logistic-regression comparison, datasets) |
| Local linearity check report | `docs/LOCAL_LINEARITY_REPORT.md` | done (3 ResNet seeds, 5 sigmas) |
| Exact feature-subset benchmarks (RQ2) | `scripts/analyze_exact_subsets.py`, `src/metrics/exact_subsets.py`, `docs/EXACT_SUBSETS.md`, `report/tables/exact_subsets*.csv`, `report/figures/exact_subsets.png` | done: scored all 1,024 feature subsets per input on MAGIC and Covertype (100 pts, 3 ResNet seeds) and compared the best subset at each size with the best single ranking; all four methods sit 2.90-3.32 logits from the best single ranking, and ranking `V1` features by support for the prediction improves Covertype `fid-` by 1.08 logits but moves the retained-input logit 0.49 further from the original |
| Absolute sufficiency and exact Baseline Shapley (RQ2) | `scripts/analyze_shapley.py`, `src/explainers/shapley.py`, `docs/SHAPLEY_SUFFICIENCY.md`, `report/tables/shapley_*.csv`, `report/figures/shapley_sufficiency.png` | done: five methods compared on absolute sufficiency error (seed 0) and on signed removal, retention and mask infidelity (3 seeds); exact Shapley has the lowest mean absolute error (1.40 logits vs 1.63 MAGIC and 1.72 Covertype for `V1 IG`) and cuts mask infidelity vs `V1 IG` by 49% (MAGIC) and 59% (Covertype), with no clear `fid-` gain on MAGIC; the result is specific to the shared mean-replacement masking rule |
| Unified final synthesis report | `report/FINAL_REPORT.md` | done (answers RQ1–RQ6 and proposal success criteria across all stages) |
| Remaining / optional items | | Optional TabM secondary target, target hyperparameter tuning (skipped D9), and group sign-off on D16/D33/D41 |

Documentation to use when writing or reading the reports:

- `report/FINAL_REPORT.md`: end-to-end synthesis answering RQ1–RQ6 and the proposal criteria.
- `docs/SURROGATE_EXPLAINERS_REPORT.md`: downstream interpretability evaluation of V0–V3 surrogates vs baselines.
- `docs/SURROGATE_REPORT.md`, `docs/SURROGATE_MODELS.md`: surrogate fidelity (V0–V3) and checkpoint guide.
- `report/BASELINE_REPORT.md`: baseline explainers and sanity checks.
- `docs/TARGET_MODELS_REPORT.md`, `docs/LOCAL_LINEARITY_REPORT.md`: target training, logistic reference, and local linearity checks.
- `docs/EXPERIMENT_LOG.md`: one row per run plus hand-written notes.
- `docs/DESIGN_DECISIONS.md`: every choice (D1–D62), its reason, and open items.
- `docs/DATA.md`, `docs/ENVIRONMENT.md`: datasets, splits, software and hardware.
- `runs/<run>/`: config, environment (versions, git commit, config hash), per-seed metrics and
  loss curves, checkpoints, and a paste-ready `summary.md`.

Reproduce the target model, surrogate explainers, and tests:

```bash
.venv/bin/python scripts/train_target.py --config configs/target_breast_cancer_resnet.yaml
.venv/bin/python scripts/run_surrogate_explainers.py --config configs/surrogate_explainers.yaml
.venv/bin/python scripts/analyze_surrogate_explainers.py --config configs/surrogate_explainers.yaml
.venv/bin/python -m pytest
```

Load a stored model (returns the model in eval mode and the checkpoint with scaler, feature
names and split indices):

```python
from src.models.tab_resnet import load_checkpoint
model, ckpt = load_checkpoint("runs/target_breast_cancer_resnet/seed_0/model.pt")
```
