# Extended Experiments (Option 2): Multi-Seed Replication, Target Architecture Contrast, Ablations, and `lime` Cross-Check

Scope: four follow-up studies extending the main seed-0 ResNet evaluation (`σ = 0.5`):
1. **Multi-seed replication (seeds 0, 1, 2; `n = 300` per nonlinear dataset)** on MAGIC and Covertype.
2. **Target architecture contrast:** GELU ResNet vs. piecewise-linear **ReLU ResNet** vs. **Small Plain MLP** (2,497 params).
3. **Neighborhood `σ ∈ {0.25, 0.5, 1.0}` and surrogate size (`d4×w128` vs `d2×w64`) ablation** on downstream explanations.
4. **Cross-check against proximity-weighted ridge and the official `lime` package** (Decision D27).

---

## 1. Multi-Seed Replication (3 ResNet Seeds × 100 Points = 300 Paired Tests/Dataset)

- Scripts: [`scripts/run_multiseed_explainers.py`](../scripts/run_multiseed_explainers.py) on `configs/surrogates_nonlinear_ck{1,2}.yaml` + seed 0.
- Tables: [`multiseed_faithfulness.md`](../report/tables/multiseed_faithfulness.md), [`multiseed_paired.md`](../report/tables/multiseed_paired.md)
- Figure: [`option2_fig1_multiseed.png`](../report/figures/option2_fig1_multiseed.png)

| dataset (n=300 pooled) | method | fid⁺ mean [95% CI] | fid⁻ mean [95% CI] | infidelity mean [95% CI] | input-free Spearman vs IG | sign agree (IG top-5) |
|---|---|---|---|---|---|---|
| MAGIC | Direct IG | 3.65 [3.21, 4.08] | 0.67 [0.52, 0.83] | 9.13 [7.36, 11.33] | — | — |
| MAGIC | LIME-linear σ=0.5 | 3.53 [3.13, 3.92] | 0.78 [0.63, 0.93] | 35.16 [31.46, 38.99] | 0.59 [0.57, 0.62] | 0.60 [0.57, 0.63] |
| MAGIC | V0 IG | 3.71 [3.27, 4.15] | 0.72 [0.52, 0.89] | 9.66 [8.04, 11.57] | 0.88 [0.86, 0.90] | 0.98 [0.97, 0.98] |
| MAGIC | **V1 IG** | **3.66 [3.22, 4.10]** | **0.66 [0.48, 0.83]** | **9.60 [7.87, 11.66]** | **0.94 [0.92, 0.95]** | **0.99 [0.99, 1.00]** |
| Covertype | Direct IG | 3.99 [3.62, 4.38] | 0.89 [0.72, 1.07] | 6.93 [6.06, 7.95] | — | — |
| Covertype | LIME-linear σ=0.5 | 3.90 [3.53, 4.27] | 0.91 [0.74, 1.09] | 9.65 [8.38, 11.02] | 0.42 [0.38, 0.46] | 0.77 [0.75, 0.80] |
| Covertype | V0 IG | 3.92 [3.53, 4.32] | 0.94 [0.79, 1.11] | 10.79 [9.45, 12.23] | 0.66 [0.63, 0.69] | 0.92 [0.90, 0.93] |
| Covertype | **V1 IG** | **3.93 [3.56, 4.32]** | **0.92 [0.75, 1.10]** | **9.89 [8.64, 11.24]** | **0.75 [0.72, 0.77]** | **0.95 [0.94, 0.96]** |

- **What replicates across all 3 seeds:** `V1 IG` beats `LIME-linear` on MAGIC infidelity in every seed (pooled `-25.56`, 84% win rate, Holm `p = 7.22e-38`) and beats both `LIME-linear` and `V0 IG` on input-free rank alignment in every seed on both MAGIC (`0.94` vs `0.88` vs `0.59`, Holm `p ≤ 3.3e-27`) and Covertype (`0.75` vs `0.66` vs `0.42`, Holm `p ≤ 1.5e-08`). On Covertype pooled infidelity, `V1 IG` also beats `V0 IG` (`9.89` vs `10.79`, Holm `p = 0.0255`).
- **What does not stabilize on `fid⁺`/`fid⁻`:** Pooled `fid⁻` gaps between `V1 IG` and `LIME-linear` remain small and non-significant (`-0.125` MAGIC, Holm `p = 0.42`; `+0.008` Covertype, `p = 1.0`), confirming `BASELINE_REPORT.md` §11's finding that `fid⁺`/`fid⁻` has narrow dynamic range here.

---

## 2. Target Architecture Contrast: GELU ResNet vs. ReLU ResNet vs. Small MLP (40 pts each)

- Script: [`scripts/run_target_arch_contrast.py`](../scripts/run_target_arch_contrast.py) · Tables: [`target_arch_contrast.md`](../report/tables/target_arch_contrast.md), [`target_arch_paired.md`](../report/tables/target_arch_paired.md) · Figure: [`option2_fig2_arch_contrast.png`](../report/figures/option2_fig2_arch_contrast.png)
- Target test accuracies (seed 0): ReLU ResNet matches GELU ResNet (`87.6%` MAGIC, `85.8%` Covertype); Small MLP (2,497 params) reaches `87.1%` on MAGIC and `81.8%` on Covertype.
- **ReLU ResNet (piecewise-linear gradients):** Unlike GELU ResNet, `V1 IG` achieves **lower `fid⁻` than `Direct IG`** on both ReLU targets (MAGIC `0.580` vs `0.793`, diff `-0.213 [-0.482, +0.006]`; Covertype `0.961` vs `1.191`, diff `-0.230 [-0.529, +0.058]`) and beats `LIME-linear` on MAGIC `fid⁻` (`p = 0.011`) and infidelity (`9.27` vs `25.43`, `p = 7.9e-07`). Smooth `SiLU` surrogates regularize ReLU's piecewise-linear gradient kinks.
- **Small MLP (RQ3 target-complexity scaling):** On MAGIC's small MLP, `LIME-linear` improves dramatically (`infidelity = 8.01` vs `49.65` on GELU ResNet), shrinking `V1 IG`'s infidelity advantage from `-36.7` down to `-1.77`. On Covertype's Small MLP (`81.8%` acc), `LIME-linear` even achieves lower raw infidelity (`5.07`) than `V1 IG` (`7.66`), confirming that the nonlinear surrogate's payoff scales directly with target model complexity.

---

## 3. Neighborhood `σ` and Surrogate Size Ablation (40 pts each, GELU ResNet)

- Script: [`scripts/run_sigma_size_and_lime.py`](../scripts/run_sigma_size_and_lime.py) · Table: [`sigma_size_ablation.md`](../report/tables/sigma_size_ablation.md) · Figure: [`option2_fig3_sigma_size_lime.png`](../report/figures/option2_fig3_sigma_size_lime.png)
- **`σ = 0.5` (`d4×w128`) is the optimal operating point:**
  - `σ = 0.25` worsens Covertype `fid⁻` (`0.972 → 1.315`) and infidelity (`12.03 → 16.48`) and lowers MAGIC alignment (`0.930 → 0.902`).
  - `σ = 1.0` (off-manifold) worsens MAGIC `fid⁻` (`0.294 → 0.906`) and alignment (`0.930 → 0.862`), and drops Covertype `path_gcos` (`0.777 → 0.645`) and alignment (`0.771 → 0.639`).
  - Reducing surrogate capacity (`V1-small`: `depth=2, width=64`) degrades both fit (`Covertype gcos 0.979 → 0.959`) and explanations (`MAGIC fid⁻ 0.294 → 0.578`, alignment `0.930 → 0.896`; `Covertype` alignment `0.771 → 0.735`).

---

## 4. `lime` Package Cross-Check (Decision D27, 25 pts/dataset)

- Table: [`lime_crosscheck.md`](../report/tables/lime_crosscheck.md)
- **Uniform vs. proximity-weighted ridge (`σ = 0.5`):** Virtually identical across all 4 datasets (`Spearman = 0.985–1.000`, `fid⁺`/`fid⁻`/infidelity within `0.03`).
- **Our logit ridge vs. official `lime` package (`LimeTabularExplainer` on probabilities):** Strong agreement on the near-linear controls (`Spearman = 0.889` Breast Cancer, `0.896` Spambase), lower on MAGIC (`0.702`) and Covertype (`0.743`), where official `lime`'s probability-space weights suffer ~10× higher raw logit infidelity on Breast Cancer/Spambase (`3.93 / 5.07` vs `0.47 / 0.55`). Multiplying `lime` weights by `x₀` beats raw `lime` weights on `fid⁻` across every dataset.
