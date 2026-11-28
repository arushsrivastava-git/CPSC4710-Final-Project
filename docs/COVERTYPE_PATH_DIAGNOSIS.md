# Covertype IG-Path Diagnosis and Fix

Scope: testing why `V1 IG` trailed `Direct IG` on Covertype mask infidelity (`10.74` vs `6.99`) and rank alignment (`0.75` vs `0.91` on MAGIC), and verifying two remedies.

- Script: [`scripts/test_covertype_path_fix.py`](../scripts/test_covertype_path_fix.py)
- Tables: [`covertype_path_baseline_test.csv`](../report/tables/covertype_path_baseline_test.csv), [`covertype_path_augmented_summary.md`](../report/tables/covertype_path_augmented_summary.md)
- Figure: [`covertype_path_fix.png`](../report/figures/covertype_path_fix.png)

---

## 1. Diagnosis (Part A — all 100 Covertype test points)

Every one of the 100 Covertype test points lies **outside** the Gaussian ball radius `σ√d = 0.5 × √10 ≈ 1.58` around the global IG baseline `x' = 0` (`||x₀|| > 1.58` for 100/100 points). Distance `||x₀||` correlates significantly with lower path gradient cosine (`Spearman = -0.440`, `p = 4.55e-06`) and higher infidelity penalty (`Spearman = +0.446`, `p = 3.32e-06`).

Comparing `x' = 0` against an **in-ball baseline** `x'_ball` (projecting `0` onto the `σ√d` sphere around `x₀`) on the **existing saved `V1` surrogates** (no retraining):

| IG baseline | Direct IG infidelity | V1 IG infidelity | V1 − Direct [95% CI] | Wilcoxon p | Raw Spearman (V1 vs Direct) |
|---|---|---|---|---|---|
| `x' = 0` (global mean, outside ball) | 6.99 | 10.74 | +3.75 [+2.28, +5.42] | 1.57e-10 | 0.806 [0.771, 0.839] |
| `x'_ball` (inside `σ√d` ball) | 2.06 | **2.07** | **+0.01 [-0.08, +0.11]** | **0.770** | **0.940 [0.927, 0.952]** |

**Takeaway:** The Covertype `V1 IG` infidelity gap completely disappears once IG does not extrapolate outside the surrogate's training cloud.

---

## 2. Path-Augmented Sobolev Training (Part B — 20 Covertype points, same 4,000-sample budget)

On 20 Covertype test points (the 10 worst `path_gcos` points + 10 stratified across the rest), we retrained `V1` (`depth=4, width=128, SiLU, λ=10`) using the **exact same 4,000 train / 1,000 val sample budget**, splitting it into **3,200 Gaussian (`σ = 0.5`) samples + 800 noisy IG-path samples** (`α·x₀ + 0.1·ε`, `α ~ U(0, 1)`; `800 + 200` val):

| subset | cloud gcos (`V1 → V1+path`) | path gcos (`V1 → V1+path`) | \|Δ total effect\| (`V1 → V1+path`) | infidelity (`Direct \| V1 → V1+path`) | fid⁻ (`Direct \| V1 → V1+path`) | input-free Spearman (`V1 → V1+path`) |
|---|---|---|---|---|---|---|
| All 20 pts | 0.985 → **0.983** | 0.657 → **0.997** | 2.48 → **0.01** | 9.45 \| 14.83 → **9.47** | 0.68 \| 0.49 → 0.72 | 0.729 → **0.995** |
| 10 worst `path_gcos` | 0.985 → **0.984** | 0.523 → **0.997** | 3.36 → **0.01** | 13.80 \| 21.05 → **13.80** | 0.53 \| 0.29 → 0.62 | 0.650 → **0.995** |
| 10 stratified | 0.984 → **0.982** | 0.790 → **0.998** | 1.59 → **0.02** | 5.09 \| 8.61 → **5.13** | 0.84 \| 0.69 → 0.82 | 0.808 → **0.995** |

**Takeaway:** Allocating 20% of the existing 4,000-sample budget along the IG path keeps in-cloud `gcos` virtually untouched (`0.985 → 0.983`), boosts `path_gcos` from `0.657 → 0.997`, eliminates `|Δ total effect|` (`2.48 → 0.01` logits), matches `Direct IG` infidelity (`9.47` vs `9.45`; `13.80` vs `13.80` on the 10 worst points), and raises input-free Spearman alignment from `0.729 → 0.995`.
