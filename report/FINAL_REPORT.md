# Can a Nonlinear Surrogate Model Provide More Faithful Explanations of a White-Box Model?

**CPSC 4710 Final Synthesis Report** · Arush Srivastava, Anay Seth, Lucas Papamitsakis

This document synthesizes all completed stages of the project into direct answers to the research questions and proposal success criteria. Detailed stage reports:
- Target models & linear reference: [`docs/TARGET_MODELS_REPORT.md`](../docs/TARGET_MODELS_REPORT.md)
- Local linearity check: [`docs/LOCAL_LINEARITY_REPORT.md`](../docs/LOCAL_LINEARITY_REPORT.md)
- Baselines & sanity checks: [`report/BASELINE_REPORT.md`](BASELINE_REPORT.md)
- Surrogate V0–V3 fidelity & cost: [`docs/SURROGATE_REPORT.md`](../docs/SURROGATE_REPORT.md)
- Surrogate V0–V3 explainability evaluation: [`docs/SURROGATE_EXPLAINERS_REPORT.md`](../docs/SURROGATE_EXPLAINERS_REPORT.md)
- Exploratory Data Analysis (EDA): [`docs/EDA_REPORT.md`](../docs/EDA_REPORT.md)
- Covertype IG-path diagnosis & fix: [`docs/COVERTYPE_PATH_DIAGNOSIS.md`](../docs/COVERTYPE_PATH_DIAGNOSIS.md)
- Extended studies (3-seed replication, ReLU/Small-MLP contrast, `σ`/size ablation, `lime` cross-check): [`docs/OPTION2_REPORT.md`](../docs/OPTION2_REPORT.md)
- Exact feature-subset benchmarks (distance of each method from the best ranking): [`docs/EXACT_SUBSETS.md`](../docs/EXACT_SUBSETS.md)
- Absolute sufficiency & exact Baseline Shapley: [`docs/SHAPLEY_SUFFICIENCY.md`](../docs/SHAPLEY_SUFFICIENCY.md)

---

## 1. Executive Verdict

**Yes — relative to LIME-style linear surrogates on genuinely nonlinear tabular models, and with Sobolev gradient matching improving alignment over output-only distillation. However, on a smooth white-box model (GELU Tabular ResNet), a local nonlinear surrogate matches rather than outperforms Direct IG.**

- **Proposal Success Criterion 1 (*high local surrogate quality in both outputs and gradients*): Met.** At `σ = 0.5`, LIME-linear fails the pre-registered fidelity gate (`R² ≥ 0.9`, `gcos ≥ 0.8`) on **99% of MAGIC** and **100% of Covertype** points. All nonlinear MLP surrogates pass on **100%** of points (`R² = 0.998`, `gcos = 0.994` macro-averaged for Sobolev **V1**), and V1 beats output-only **V0** in **100% of 626 paired fits** on gradient cosine.
- **Proposal Success Criterion 2 (*better `fid⁺` and `fid⁻` than baselines*): Partially met (strong vs. LIME-linear on MAGIC and Breast Cancer; tied with Direct IG).** On MAGIC, `V1 IG` improves `fid⁻` over `LIME-linear (σ=0.5)` (`0.54` vs `0.94`, `p = 0.0156`, Holm `p = 0.188`) and over `V0 IG` (`0.72 → 0.54`, `p = 0.0445`), matching `Direct IG` (`0.54`). On Covertype (`n = 100`), `fid⁺`/`fid⁻` differences are within noise. Where headroom is largest — **mask infidelity** and **input-free rank/sign agreement with Direct IG** — `V1 IG` beats `LIME-linear` decisively on MAGIC (4× lower infidelity, `0.91` vs `0.58` input-free Spearman, `0.99` vs `0.54` top-5 sign agreement) and on Covertype (`0.75` vs `0.42` input-free Spearman, `0.95` vs `0.79` sign agreement).

---

## 2. Experimental Setup Across Stages

1. **Datasets (`docs/DATA.md`):**
   - **Controls (proposal datasets, near-linear):** Breast Cancer Wisconsin (569 × 30, 86 test) and Spambase (4,601 × 57, `log1p` + standardized, 691 test).
   - **Main nonlinear testbeds (added per D16):** MAGIC Gamma Telescope (19,020 × 10, 2,853 test) and Covertype binary (20,000-row subsample × 10 continuous features, 3,000 test).
   - Stratified 70/15/15 split (`split_seed = 0`); `StandardScaler` fit on training split only.
2. **Target model (`src/models/tab_resnet.py`):** 4-block GELU Tabular ResNet (~266k–273k params) predicting positive-class logit, trained with 3 seeds per dataset (`test acc`: Breast Cancer 94.2%, Spambase 95.0%, MAGIC 87.6%, Covertype 85.5%). ResNet beats tuned logistic regression by `+9.2` pts on MAGIC and `+9.5` pts on Covertype, while tying/trailing it on Spambase/Breast Cancer.
3. **Surrogates (`σ = 0.5`, 4,000 train + 1,000 early-stop + 5,000 held-out samples per test point):**
   - **LIME-linear:** proximity-uniform ridge (`α = 0.001`).
   - **Nonlinear MLP (`depth=4, width=128, SiLU`, 53k params):** **V0** (output MSE), **V1** (Sobolev: output + normalized gradient MSE, `λ = 10`), **V2** (output + cosine gradient loss, `λ = 10`), **V3** (`V1` + biased MMD² on probabilities, `μ = 10`).
4. **Explainers & metrics:** `IG` (100 trapezoid steps, `x' = 0`), `SmoothGrad` (`n = 100, σ = 0.25`), `SmoothGrad × input`, and `Gradient × input` run on seed-0 target and all 1,544 saved surrogates (86 Breast Cancer + 100 each Spambase/MAGIC/Covertype), scored against the target ResNet on `fid⁺`, `fid⁻`, mask infidelity (256 masks), max-sensitivity (30 points), input-free rank agreement (`att/x0` on `|x0| > 0.05`), and opposite-class removal sensitivity.

---

## 3. Summary Numbers (ResNet Seed 0, `σ = 0.5`)

| dataset | method | surrogate R² / gcos | fid⁺ mean | fid⁻ mean | infidelity mean | input-free Spearman vs IG | sign agree (IG top-5) |
|---|---|---|---|---|---|---|---|
| Breast Cancer (n=86) | Direct IG | — | 3.95 | 0.38 | 1.09 | — | — |
| Breast Cancer | LIME-linear σ=0.5 | 0.949 / 0.985 | 3.83 | 0.44 | 0.52 | 0.88 | 1.00 |
| Breast Cancer | V0 IG | 0.9996 / 0.9996 | 3.89 | 0.40 | 0.32 | 0.95 | 1.00 |
| Breast Cancer | V1 IG | 1.0000 / 0.9999 | 3.91 | 0.40 | 0.51 | 0.97 | 1.00 |
| Spambase (n=100) | Direct IG | — | 3.70 | 0.14 | 0.43 | — | — |
| Spambase | LIME-linear σ=0.5 | 0.959 / 0.984 | 3.63 | 0.16 | 0.60 | 0.90 | 1.00 |
| Spambase | V0 IG | 0.9995 / 0.9994 | 3.69 | 0.15 | 0.23 | 0.97 | 1.00 |
| Spambase | V1 IG | 1.0000 / 0.9999 | 3.70 | 0.15 | 0.33 | 0.99 | 1.00 |
| MAGIC (n=100) | Direct IG | — | 3.90 | 0.54 | 11.08 | — | — |
| MAGIC | LIME-linear σ=0.5 | 0.582 / 0.510 | 3.54 | 0.94 | 49.56 | 0.58 | 0.54 |
| MAGIC | V0 IG | 0.998 / 0.985 | 3.92 | 0.72 | 11.88 | 0.84 | 0.96 |
| MAGIC | V1 IG | 0.9996 / 0.997 | 3.84 | 0.54 | 11.98 | 0.91 | 0.99 |
| Covertype (n=100) | Direct IG | — | 4.35 | 0.83 | 6.99 | — | — |
| Covertype | LIME-linear σ=0.5 | 0.561 / 0.522 | 4.30 | 1.00 | 10.13 | 0.42 | 0.79 |
| Covertype | V0 IG | 0.972 / 0.937 | 4.26 | 0.95 | 11.34 | 0.68 | 0.93 |
| Covertype | V1 IG | 0.994 / 0.980 | 4.26 | 0.90 | 10.74 | 0.75 | 0.95 |

---

## 4. Answers to Research Questions (RQ1–RQ6)

- **RQ1 (Surrogate fidelity & cost):** Yes — Sobolev training (**V1**) improves gradient cosine over **V0** on 100% of 626 paired fits (`+0.015` overall, `+0.047` on Covertype) while also improving output `R²` (`0.992 → 0.998`). **V2** (cosine gradient) and **V3** (+MMD on probabilities) tie **V1** within `0.002` `gcos` (V3 adds no benefit). On an idle M4 (1 CPU thread, `runs/surrogates_timing_clean/`), median fit times are **3.12 s** (`V0`, `0.010 s/epoch`), **17.05 s** (`V1`, ~5.5× `V0`: ~2× per-epoch cost × ~2.4× epochs), **12.77 s** (`V2`), and **37.47 s** (`V3`, ~6× `V0` per epoch); three individual fits still saw macOS efficiency-core slowdowns inflating mean wall time (`119.3 s` for `V1`).
- **RQ2 (Explanation faithfulness):** `V1 IG` clearly outperforms `LIME-linear` on MAGIC (`fid⁻ 0.54` vs `0.94`; 4× lower infidelity; `0.91` vs `0.58` input-free rank agreement; `0.99` vs `0.54` sign agreement) and on Covertype alignment (`0.75` vs `0.42`). It outperforms `V0 IG` on alignment (`0.84 → 0.91` MAGIC, `0.68 → 0.75` Covertype) and MAGIC `fid⁻` (`0.72 → 0.54`). Against `Direct IG` on the target, `V1 IG` matches rather than surpasses it, and loses on Covertype infidelity (`10.74` vs `6.99`) due to out-of-cloud path error.
  - **Exact-subset ceiling (`docs/EXACT_SUBSETS.md`):** Across 3 ResNet seeds on MAGIC and Covertype, all four methods average `2.90–3.32` logits from the best single ranking for each metric, so the small differences between methods leave substantial headroom under the project's masking rule. On Covertype seed 0, ranking `V1` features by support for the prediction improves `fid⁻` by `1.08` logits but increases the absolute change in the retained-input logit by `0.49`, because a signed score can reward predictions that overshoot the original.
  - **Score preservation & exact Baseline Shapley (`docs/SHAPLEY_SUFFICIENCY.md`):** Signed `fid⁻` rewards increases in confidence, so the absolute logit change after retaining the top `k` features was also measured. On seed 0, exact Shapley has the lowest mean absolute error of the five methods (`1.40` logits on each dataset vs `1.63` MAGIC and `1.72` Covertype for `V1 IG`), and across 3 seeds it cuts mask infidelity relative to `V1 IG` by `49%` (MAGIC) and `59%` (Covertype). Shapley computes contributions from every feature subset under the same mean-replacement rule used for evaluation, so the result is specific to that masking task.
- **RQ3 (Surrogate & target complexity):**
  - Surrogate tuning (`SURROGATE_V0.md`): smooth activations (SiLU/GELU) beat ReLU (`gcos 0.971` vs `0.932`), dropout hurts, and shrinking to `depth=2, width=64` degrades downstream explanations (`MAGIC fid⁻ 0.294 → 0.578`, agreement `0.930 → 0.896`).
  - Target contrast (`OPTION2_REPORT.md` §2): On a small plain MLP (`2,497` params), `LIME-linear` improves sharply on MAGIC (`infidelity 8.01` vs `49.65` on GELU ResNet), shrinking `V1 IG`'s advantage from `-36.7` to `-1.77` — confirming the nonlinear surrogate's payoff grows with target complexity. Conversely, on a piecewise-linear **ReLU ResNet**, smooth `V1 IG` actually outperforms noisy `Direct IG` on `fid⁻` on both datasets (MAGIC `0.580` vs `0.793`; Covertype `0.961` vs `1.191`).
- **RQ4 (Dataset effects):** Conclusions hold cleanly across dataset regimes: gains are minimal on near-linear controls (Breast Cancer, Spambase) where LIME-linear already reaches `R² ≈ 0.95`, and largest on locally nonlinear datasets (MAGIC, Covertype).
- **RQ5 (Correlated features):** On near-duplicate pairs (`|r| ≥ 0.9`: 22 pairs in Breast Cancer, `word_freq_857/415` in Spambase, `fConc/fConc1` in MAGIC), `V1 IG` closely preserves Direct IG’s feature ordering (**2.9–3.0%** ranking flips), whereas `LIME-linear (σ=0.5)` flips **8.5–20.0%** and `SmoothGrad×input` flips **9.7–17.0%**.
- **RQ6 (Explainer, baseline & path sensitivity):**
  - Opposite-class removal baseline preserves the ordering (`Direct IG ≈ V1 IG ≤ LIME-linear`).
  - `V1 SmoothGrad×input` reproduces `Direct SmoothGrad×input` at `0.99–1.00` input-free Spearman because it stays inside the `σ`-ball.
  - `IG(g)` relies on the path `x' = 0 → x0`: per-point `path_gcos` correlates strongly with `V1 IG` agreement (`ρ = +0.46` Covertype to `+0.96` Spambase), explaining Covertype’s infidelity gap vs `Direct IG`. Still, `V1 IG` beats `V1 SG×in` on Covertype across infidelity (`10.7` vs `16.0`), agreement (`0.75` vs `0.50`), and sign agreement (`0.95` vs `0.81`).
  - **Path-fix confirmation (`docs/COVERTYPE_PATH_DIAGNOSIS.md`):** Keeping IG inside the `σ√d` ball (`x'_ball`) erases the Covertype infidelity gap (`2.07` vs `2.06`, `p = 0.77`), and splitting 20% of the 4,000-sample training budget onto the IG path (`V1+path`, 20 Covertype points) keeps in-cloud `gcos` (`0.985 → 0.983`), lifts `path_gcos` (`0.657 → 0.997`), eliminates `|Δ total effect|` (`2.48 → 0.01`), matches `Direct IG` infidelity (`9.47` vs `9.45`), and lifts input-free Spearman (`0.729 → 0.995`).
  - **Multi-seed & `σ`/LIME checks (`docs/OPTION2_REPORT.md`):** MAGIC infidelity and MAGIC/Covertype rank alignment replicate across all 3 ResNet seeds (`n = 300`, Holm `p ≤ 1.5e-08`), `σ = 0.5` beats `0.25` and `1.0`, and uniform ridge matches proximity-weighted ridge (`Spearman ≥ 0.985`).

---

## 5. Key Limitations & Remaining Work

1. **Multi-seed explainers cover MAGIC & Covertype (`n = 300`); controls stay on seed 0:** Breast Cancer and Spambase explainers remain at seed 0 (`n = 86/100`), though their linear baseline is already near-saturated across seeds.
2. **Optional / deferred items:** Secondary **TabM** target architecture and target ResNet hyperparameter tuning (D9) were not run.
3. **Open team sign-offs (`docs/DESIGN_DECISIONS.md`):** D16 (added datasets), D33 (reporting infidelity + input-free agreement alongside `fid⁺`/`fid⁻`), and D41/D53 (V3 MMD definition or removal).
4. **EDA completed (`docs/EDA_REPORT.md`):** Validates `log1p` on Spambase (D8: halves skew, `+2.32%` LR accuracy) and documents all 24 correlated feature pairs (`|r| ≥ 0.90`).
