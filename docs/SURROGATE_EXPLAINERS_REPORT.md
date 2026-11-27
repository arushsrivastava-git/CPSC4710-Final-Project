# Surrogate Explainer Evaluation: Do Nonlinear and Sobolev-Trained Surrogates Yield More Faithful Explanations?

Scope: downstream explainability evaluation of the saved per-point V0–V3 MLP surrogates (`artifacts/surrogates/`, Tabular ResNet seed 0, `sigma = 0.5`) compared against **Direct IG / Direct SmoothGrad** on the target ResNet and **LIME-style linear surrogates** on the exact same test points (`runs/baselines/`, 86 points on Breast Cancer, 100 each on Spambase, MAGIC, Covertype).

- Code: [`scripts/run_surrogate_explainers.py`](../scripts/run_surrogate_explainers.py), [`scripts/analyze_surrogate_explainers.py`](../scripts/analyze_surrogate_explainers.py), [`src/metrics/explanation_metrics.py`](../src/metrics/explanation_metrics.py).
- Config: [`configs/surrogate_explainers.yaml`](../configs/surrogate_explainers.yaml).
- Raw run outputs: `runs/surrogate_explainers/{per_point.csv, attributions.npz, summary.md}`.
- Tables & figures: `report/tables/surrogate_exp_*.md`, `report/figures/surrogate_exp_fig*.png`.

---

## 1. Headline Summary

1. **V1 (Sobolev) clearly outperforms LIME-linear on nonlinear datasets, especially on explanation agreement and infidelity.**
   - On **MAGIC**, `V1 IG` beats `LIME-linear (σ=0.5)` on `fid⁻` (`0.54` vs `0.94`, diff `-0.40 [-0.78, -0.11]`, Wilcoxon `p = 0.016`, Holm `p = 0.19`), cuts mask infidelity by **4×** (`11.98` vs `49.56`, 86% win rate, Holm `p = 2.2e-14`), raises input-free rank agreement with Direct IG from `0.58` to **`0.91`**, and raises top-5 sign agreement from chance (`0.54`) to **`0.99`**.
   - On **Covertype**, `fid⁺`/`fid⁻` and infidelity are statistically tied between `V1 IG` (`fid⁻ 0.90`, infid `10.74`) and `LIME-linear σ=0.5` (`fid⁻ 1.00`, infid `10.13`), but `V1 IG` raises input-free rank agreement with Direct IG from `0.42` to **`0.75`** and top-5 sign agreement from `0.79` to **`0.95`**.
   - On the near-linear controls (**Breast Cancer**, **Spambase**), `V1 IG` edges out `LIME-linear` slightly on `fid⁺`/`fid⁻` (`+0.07` to `+0.08` on `fid⁺`, `-0.02` to `-0.04` on `fid⁻`) and improves optimally scaled infidelity (`0.15` vs `0.18`, `0.14` vs `0.20`).
2. **Sobolev gradient training (V1) improves downstream alignment over output-only distillation (V0), though `fid⁺`/`fid⁻` gaps are mostly small.**
   - `V1 IG` improves input-free Spearman vs Direct IG over `V0 IG` on MAGIC (`0.91` vs `0.84`) and Covertype (`0.75` vs `0.68`), and reduces `fid⁻` on MAGIC from `0.72` (`V0 IG`) to `0.54` (`V1 IG`, matching `Direct IG` at `0.54`; uncorrected `p = 0.045`, Holm `p = 0.49`).
   - Across `V1`, `V2`, and `V3`, downstream explanation quality (`fid⁺`, `fid⁻`, infidelity, agreement) is practically tied.
3. **Local surrogate explainers match their target counterparts almost 1:1, while path-based IG suffers on Covertype due to out-of-cloud path error.**
   - `V1 SmoothGrad×input` matches `Direct SmoothGrad×input` with **0.99–1.00** input-free Spearman and virtually identical `fid⁺`, `fid⁻`, and infidelity across all 4 datasets.
   - By contrast, `V1 IG` loses ground to `Direct IG` on **Covertype** infidelity (`10.74` vs `6.99`, Holm `p = 2.0e-09`), consistent with Covertype's lower path gradient cosine (`0.77` along `x'=0 → x0`).
4. **Even with lower path fidelity on Covertype, `IG(g)` still beats `SmoothGrad×input(g)` on the same surrogates.**
   - On Covertype V1, `V1 IG` outperforms `V1 SG×in` on infidelity (`10.7` vs `16.0`, `p = 1.4e-05`), input-free agreement with Direct IG (`0.75` vs `0.50`, `p = 1.1e-10`), and top-5 sign agreement (`0.95` vs `0.81`, `p = 1.2e-08`).
5. **Correlated features (RQ5):** `V1 IG` preserves Direct IG's feature ordering on near-duplicate pairs (`|r| ≥ 0.9`) with only **2.9%–3.0%** disagreement across Breast Cancer (22 pairs), Spambase (1 pair), and MAGIC (1 pair), vs. **8.5%–20%** for `LIME-linear (σ=0.5)` and **9.7%–17%** for `SmoothGrad×input`.

---

## 2. Faithfulness Against the Target ResNet (`fid⁺` / `fid⁻`)

All faithfulness metrics are evaluated directly on the **target ResNet `f`** (`x' = 0` baseline; higher `fid⁺` is better, lower `fid⁻` is better). Full table: [`report/tables/surrogate_exp_faithfulness.md`](../report/tables/surrogate_exp_faithfulness.md); paired Wilcoxon tests: [`report/tables/surrogate_exp_paired_tests.md`](../report/tables/surrogate_exp_paired_tests.md).

| dataset | method | fid⁺ mean [95% CI] | fid⁻ mean [95% CI] | infidelity mean [95% CI] | input-free Spearman vs Direct IG | sign agree (IG top-5) |
|---|---|---|---|---|---|---|
| Breast Cancer | Direct IG | 3.95 [3.65, 4.25] | 0.38 [0.32, 0.45] | 1.09 [0.87, 1.32] | — | — |
| Breast Cancer | LIME-linear σ=0.5 | 3.83 [3.53, 4.11] | 0.44 [0.38, 0.50] | 0.52 [0.44, 0.60] | 0.88 [0.86, 0.90] | 1.00 |
| Breast Cancer | V0 IG | 3.89 [3.59, 4.18] | 0.40 [0.34, 0.47] | 0.32 [0.27, 0.37] | 0.95 [0.94, 0.97] | 1.00 |
| Breast Cancer | V1 IG | 3.91 [3.61, 4.19] | 0.40 [0.34, 0.46] | 0.51 [0.42, 0.61] | 0.97 [0.96, 0.98] | 1.00 |
| Spambase | Direct IG | 3.70 [3.30, 4.08] | 0.14 [0.07, 0.20] | 0.43 [0.33, 0.53] | — | — |
| Spambase | LIME-linear σ=0.5 | 3.63 [3.24, 4.00] | 0.16 [0.10, 0.23] | 0.60 [0.48, 0.73] | 0.90 [0.89, 0.91] | 1.00 |
| Spambase | V0 IG | 3.69 [3.30, 4.09] | 0.15 [0.09, 0.22] | 0.23 [0.17, 0.33] | 0.97 [0.96, 0.98] | 1.00 |
| Spambase | V1 IG | 3.70 [3.29, 4.10] | 0.15 [0.08, 0.21] | 0.33 [0.23, 0.44] | 0.99 [0.98, 0.99] | 1.00 |
| MAGIC | Direct IG | 3.90 [3.10, 4.67] | 0.54 [0.22, 0.84] | 11.08 [7.52, 16.42] | — | — |
| MAGIC | LIME-linear σ=0.5 | 3.54 [2.86, 4.22] | 0.94 [0.67, 1.22] | 49.56 [41.33, 58.06] | 0.58 [0.53, 0.63] | 0.54 [0.49, 0.59] |
| MAGIC | V0 IG | 3.92 [3.14, 4.67] | 0.72 [0.29, 1.06] | 11.88 [8.61, 16.40] | 0.84 [0.81, 0.87] | 0.96 [0.95, 0.98] |
| MAGIC | V1 IG | 3.84 [3.01, 4.61] | 0.54 [0.13, 0.87] | 11.98 [8.51, 16.70] | 0.91 [0.88, 0.94] | 0.99 [0.98, 1.00] |
| MAGIC | V1 SG×in | 3.74 [3.07, 4.40] | 0.78 [0.40, 1.14] | 44.86 [36.50, 53.90] | 0.57 [0.52, 0.61] | 0.64 [0.59, 0.69] |
| Covertype | Direct IG | 4.35 [3.66, 5.10] | 0.83 [0.56, 1.10] | 6.99 [5.61, 8.70] | — | — |
| Covertype | LIME-linear σ=0.5 | 4.30 [3.60, 5.02] | 1.00 [0.70, 1.32] | 10.13 [8.29, 12.33] | 0.42 [0.36, 0.48] | 0.79 [0.75, 0.83] |
| Covertype | V0 IG | 4.26 [3.52, 5.01] | 0.95 [0.69, 1.22] | 11.34 [9.02, 13.84] | 0.68 [0.63, 0.73] | 0.93 [0.90, 0.95] |
| Covertype | V1 IG | 4.26 [3.56, 4.98] | 0.90 [0.59, 1.22] | 10.74 [8.61, 13.18] | 0.75 [0.70, 0.78] | 0.95 [0.93, 0.97] |
| Covertype | V1 SG×in | 4.09 [3.39, 4.82] | 1.10 [0.81, 1.39] | 15.98 [12.70, 19.79] | 0.50 [0.44, 0.55] | 0.81 [0.77, 0.85] |

- **Alternative removal baseline** ([`surrogate_exp_removal_baseline.md`](../report/tables/surrogate_exp_removal_baseline.md)): Replacing removed features with the opposite-class training mean increases absolute drops on every dataset while preserving the relative ordering (`Direct IG` ≈ `V1 IG` better than `LIME-linear` on `fid⁻` everywhere).
- **IG completeness on surrogates** ([`surrogate_exp_supporting.md`](../report/tables/surrogate_exp_supporting.md)): Maximum `|Σ IG(g) − (g(x0) − g(x'))|` is `0.0001` (Breast Cancer, Spambase), `0.0021` (MAGIC V1), and `0.0013` (Covertype V1).
- **Max-sensitivity (30 points, `σ = 0.1`, fixed surrogate `g`):** `V1 IG` matches `Direct IG` (`0.176` vs `0.174` Breast Cancer, `0.193` vs `0.195` Spambase, `0.514` vs `0.520` MAGIC, `0.527` vs `0.543` Covertype).

---

## 3. Correlated Features (RQ5)

Full table: [`surrogate_exp_correlated_features.md`](../report/tables/surrogate_exp_correlated_features.md); summary: [`surrogate_exp_correlated_summary.md`](../report/tables/surrogate_exp_correlated_summary.md).

Mean fraction of points where a method flips the relative magnitude ranking of a correlated pair (`|r| ≥ 0.9`) compared to Direct IG:

| dataset | pairs | Direct SG×in | LIME-linear σ=0.5 | V0 IG | V1 IG | V1 SG×in |
|---|---|---|---|---|---|---|
| Breast Cancer | 22 | 0.097 | 0.085 | 0.041 | **0.029** | 0.097 |
| Spambase (`word_freq_857 / word_freq_415`) | 1 | 0.100 | 0.100 | 0.050 | **0.030** | 0.100 |
| MAGIC (`fConc / fConc1`) | 1 | 0.170 | 0.200 | **0.030** | **0.030** | 0.170 |

`V1 IG` closely mirrors Direct IG's attribution split (e.g., on `fConc / fConc1` in MAGIC: 83.3% vs 85.2% share to `fConc`, 3% ranking flips), whereas `LIME-linear` and `SmoothGrad×input` flip rankings on 17%–20% of points.

---

## 4. Failure / Path-Fidelity Link (Covertype & MAGIC)

Tables: [`surrogate_exp_ig_vs_sg.md`](../report/tables/surrogate_exp_ig_vs_sg.md), [`surrogate_exp_path_fidelity_link.md`](../report/tables/surrogate_exp_path_fidelity_link.md), [`surrogate_exp_covertype_worst_path.md`](../report/tables/surrogate_exp_covertype_worst_path.md); figure: [`surrogate_exp_fig4_path_fidelity_link.png`](../report/figures/surrogate_exp_fig4_path_fidelity_link.png).

1. **Path fidelity (`path_gcos`) directly predicts how well `IG(g)` recovers `Direct IG(f)`:** Across all four datasets under V1, per-point `path_gcos` correlates positively with input-free rank agreement (`ρ = +0.949` Breast Cancer, `+0.963` Spambase, `+0.772` MAGIC, `+0.463` Covertype, all `p < 2e-6`) and negatively with the infidelity gap relative to Direct IG on MAGIC (`ρ = -0.286`, `p = 0.004`) and Covertype (`ρ = -0.248`, `p = 0.013`). In-cloud `gcos` does not capture this failure mode because the IG baseline `x' = 0` often lies outside the `σ = 0.5` training cloud.
2. **Total effect mismatch:** Because `g(x')` extrapolates outside the cloud, `|Δ total effect|` (`|(g(x0) − g(0)) − (f(x0) − f(0))|`) averages **1.83 logits** on Covertype V1 (vs `0.35–0.68` on the other datasets), directly explaining why `V1 IG` has higher raw infidelity (`10.74` vs `6.99`) on Covertype.
3. **Why `IG(g)` still beats `SmoothGrad×input(g)` on Covertype:** Despite Covertype's lower `path_gcos` (mean `0.77`), `V1 IG` significantly outperforms `V1 SG×in` on infidelity (`10.7` vs `16.0`, `p = 1.4e-05`), input-free agreement (`0.75` vs `0.50`, `p = 1.1e-10`), and sign agreement (`0.95` vs `0.81`, `p = 1.2e-08`), with non-significant favorable trends on `fid⁺` (`+0.17`) and `fid⁻` (`-0.20`). Path integration along `x' → x0` captures global logit change better than purely local gradient smoothing, even when surrogate path fidelity is imperfect.

---

## 5. Caveats

1. **Seed 0 and 100 test points (`86` on Breast Cancer) only:** Matches the saved `artifacts/surrogates/` checkpoints (`sigma = 0.5`). As noted in [`BASELINE_REPORT.md`](../report/BASELINE_REPORT.md), `fid⁺`/`fid⁻` gaps at `n = 100` on MAGIC/Covertype have wide CIs and can vary across ResNet training seeds.
2. **Max-sensitivity for saved surrogates:** Evaluates `explainer(g, x0 + r)` holding the fitted local surrogate `g` fixed, whereas `LIME-linear` refits per perturbation `x0 + r`.
3. **V3 definition:** Uses the same unratified MMD term (D41); downstream explanations are indistinguishable from `V1` and `V2`.
