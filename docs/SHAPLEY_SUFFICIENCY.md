# Absolute Sufficiency and Exact Baseline Shapley: Which Explanations Preserve the Target Score?

Scope: testing whether the signed retention score (`fid⁻`) hides differences in how well explanations preserve the target score, and adding exact Baseline Shapley as a fifth method next to `LIME-linear`, `V0 IG`, `V1 IG` and `Direct IG` (MAGIC and Covertype, 100 test inputs per dataset, GELU ResNet targets, training-mean replacement). **Exact Baseline Shapley had the lowest mean mask infidelity of the five methods on both datasets in every target seed, and the lowest mean absolute sufficiency error in the five-way comparison on seed 0.** The original signed retention score gave a different answer on MAGIC, where `V1 IG` and Shapley were close across seeds.

- Code: [`scripts/analyze_shapley.py`](../scripts/analyze_shapley.py), [`src/explainers/shapley.py`](../src/explainers/shapley.py), [`src/metrics/faithfulness.py`](../src/metrics/faithfulness.py), [`src/metrics/exact_subsets.py`](../src/metrics/exact_subsets.py). Tests: [`tests/test_shapley.py`](../tests/test_shapley.py).
- Tables: [`shapley_summary.csv`](../report/tables/shapley_summary.csv), [`shapley_by_k.csv`](../report/tables/shapley_by_k.csv).
- Figure: [`shapley_sufficiency.png`](../report/figures/shapley_sufficiency.png).
- Raw run outputs: `runs/shapley/{per_point.csv, attributions.csv, environment.json}`.

---

## 1. Why Measure Absolute Sufficiency?

The [earlier ranking experiment](EXACT_SUBSETS.md) exposed a tension in RQ2. Ranking `V1` features by their support for the predicted class improved Covertype's signed `fid⁻` by `1.08` logits, yet moved the retained-input score an additional `0.49` logits from the original. If the original logit is `+2` and the retained inputs give `+5`, the signed drop is `-3`; an exact reproduction scores `0`. Lower `fid⁻` rewards the extra confidence.

[DeYoung et al. (2020, §4.2)](https://aclanthology.org/2020.acl-main.408.pdf) (ERASER) evaluate whether a selected rationale retains enough evidence for a prediction by measuring the change in predicted-class probability. Here the idea is adapted to the project's logit scale: how accurately do the retained features reproduce the original score in either direction?

Let `S_k` be the top `k` features ranked by absolute attribution. In `x_S`, the observed features in `S` are kept and the rest are replaced with their training means. For a target logit `f`, the **absolute sufficiency error** is

```
E_suff(x) = 1/(d − 1) · Σ_{k=1}^{d−1} |f(x) − f(x_{S_k})|
```

The absolute value is taken at each size before averaging, so a drop and an overshoot cannot cancel. Zero means exact score preservation at every size. Taking the absolute value of an archived mean `fid⁻` would lose this information.

---

## 2. Why Add Exact Shapley?

The linear surrogate estimates local slopes, and Integrated Gradients (IG) follows a continuous path from the baseline to the input. The evaluation instead removes entire groups of features, and a feature's contribution can change depending on which other features are present. Baseline Shapley measures that change by adding the feature to every possible group of peers. [Sundararajan and Najmi (2020)](https://proceedings.mlr.press/v119/sundararajan20b.html) (*The Many Shapley Values for Model Explanation*) distinguish this fixed-reference formulation from alternatives that average over a distribution of missing features.

For the full set of features `N`, define `v(S) = f(x_S)`. The attribution is

```
φᵢ = Σ_{S ⊆ N∖{i}} [v(S ∪ {i}) − v(S)] / (d · C(d−1, |S|))
```

This weights every possible predecessor-set size equally, then averages over all sets of that size. For example, if two features contribute six logits only when both are present, each receives three logits from that interaction. Features are ranked by `|φᵢ|`, the same magnitude convention as the other methods.

Both datasets have ten features. One forward batch of 1,024 retained subsets gives the values for Shapley, the metrics, and the exact benchmarks. The attributions are checked to sum to `f(x) − f(x_∅)` within `1e-10` for every input and model.

---

## 3. Results

Setup: the same 100 test inputs per dataset as the [three-seed study](OPTION2_REPORT.md), with GELU ResNet targets and training-mean replacement. `LIME-linear` is the project's ridge baseline at `σ = 0.5`. `V0` matches outputs and `V1` matches outputs and input gradients. All scores use the **target** ResNet, including scores for the surrogate explanations.

### 3.1 Absolute Error Depends on Which Features Are Retained

Mean absolute sufficiency error in logits, averaged over `k = 1, …, 9` and 100 inputs for seed 0 (lower is better). The last two columns are optimization benchmarks.

| dataset | LIME-linear | V0 IG | V1 IG | Direct IG | Exact Shapley | best single ranking | best subset per size |
|---|---|---|---|---|---|---|---|
| MAGIC | 1.722 | 1.647 | 1.626 | 1.653 | **1.401** | 0.573 | 0.419 |
| Covertype | 1.791 | 1.666 | 1.716 | 1.625 | **1.401** | 0.473 | 0.291 |

- **`V1` vs `LIME-linear`:** `V1` reduces error relative to LIME by `0.097` logits on MAGIC (paired 95% CI `[-0.262, 0.362]`) and `0.074` on Covertype (`[-0.131, 0.282]`). Both CIs include zero.
- **Shapley vs `V1`:** Shapley reduces error relative to `V1` by `0.225` on MAGIC (`[0.005, 0.499]`) and `0.316` on Covertype (`[0.140, 0.495]`). The MAGIC CI approaches zero, and both comparisons use a single target seed.
- **Signed vs absolute metric on MAGIC:** `V1` has a lower signed `fid⁻` than Shapley on seed 0 (`0.542` vs `0.643`), while Shapley keeps the original score closer in absolute terms. Across the five methods and two datasets, the retained features increase confidence beyond the original prediction in `34–40%` of seed-0 input and size combinations.

![Mean absolute logit change by number of retained features on MAGIC and Covertype for seed 0](../report/figures/shapley_sufficiency.png)

*Figure 1. Mean absolute logit change by number of retained features on MAGIC and Covertype (seed 0). Keeping two MAGIC features produces a mean error of `1.95` logits for Shapley, `2.31` for `V1` and `3.80` for LIME. The dotted curve chooses a fresh optimal subset at every size. Values by size: [`shapley_by_k.csv`](../report/tables/shapley_by_k.csv).*

- **Headroom beyond Shapley:** Dynamic programming also minimizes error over a single nested ranking for each input. Even Shapley averages `0.827` logits above that optimum on MAGIC and `0.928` on Covertype, so exact computation of the average marginal contributions still leaves room for a ranking selected explicitly for score preservation.

### 3.2 Which Findings Hold Across Target Seeds?

The repository contains complete attribution vectors for `Direct IG` and LIME across all three seeds, and for `V0` and `V1` on seed 0. Shapley was computed on all three seeds. Across those seeds the mean absolute errors for Shapley, `Direct IG` and LIME are **`1.305`, `1.483` and `1.551`** on MAGIC and **`1.368`, `1.624` and `1.702`** on Covertype. The paired CIs for both Shapley comparisons exclude zero on each dataset.

For the following three metrics all five methods can be compared across all three seeds using the [archived per-input scores](../runs/surrogate_explainers_multiseed/per_point.csv), with the same 256 random removal masks per input as the earlier study. Higher is better for removal `fid⁺`; lower is better for retention `fid⁻` and mask infidelity. Mask infidelity is the mean squared difference between the sum of removed attributions and the observed logit drop.

| dataset | metric | LIME-linear | V0 IG | V1 IG | Direct IG | Exact Shapley |
|---|---|---|---|---|---|---|
| MAGIC | Removal fid⁺ | 3.532 | 3.711 | 3.665 | 3.648 | **4.052** |
| MAGIC | Retention fid⁻ | 0.784 | 0.717 | **0.659** | 0.673 | 0.671 |
| MAGIC | Mask infidelity | 35.162 | 9.663 | 9.601 | 9.130 | **4.925** |
| Covertype | Removal fid⁺ | 3.898 | 3.918 | 3.932 | 3.994 | **4.223** |
| Covertype | Retention fid⁻ | 0.915 | 0.942 | 0.923 | 0.889 | **0.616** |
| Covertype | Mask infidelity | 9.649 | 10.788 | 9.894 | 6.935 | **4.106** |

- **Mask infidelity:** Relative to `V1`, Shapley reduces mean mask infidelity by **49% on MAGIC** and **59% on Covertype**. The paired reductions are `4.68` squared logits (95% CI `[3.12, 6.83]`) and `5.79` (`[4.44, 7.32]`). Scoring all 1,024 masks on seed 0 preserves the finding: Shapley vs `V1` scores `6.03` vs `11.84` on MAGIC and `4.27` vs `10.68` on Covertype.
- **Removal and retention:** Removing Shapley's highest-ranked features also produces larger drops than removing `V1`'s on both datasets. For signed retention, Shapley improves on `V1` by `0.307` logits on Covertype (`[0.148, 0.471]`). On MAGIC, Shapley minus `V1` is `0.013` (`[-0.137, 0.181]`).

**Takeaway:** These results qualify the project's central claim. On MAGIC the neural surrogates improve substantially over LIME at predicting masking effects, while a direct explanation based on those same feature coalitions improves further.

---

## 4. Interpretation and Caveats

1. **The evaluation favors Shapley:** Shapley uses the target's response to every training-mean mask, including all masks used for scoring. Its advantage measures how well one additive attribution vector summarizes that specific set of model responses, so the evaluation favors methods aligned with the masking task.
2. **Limited generalization evidence:** The comparison provides limited evidence about generalization to unseen perturbations, correlated features replaced with realistic values, or causal importance.
3. **Exponential cost:** Enumeration grows exponentially with the feature count (both datasets have ten features). The comparison uses the existing training and query budgets for each method.
4. **Single seed for the five-way absolute-error comparison:** Complete `V0`/`V1` attribution vectors exist only for seed 0, so section 3.1 uses a single target seed.
5. **Exploratory intervals:** For each contrast, paired differences are averaged across the available seeds within each input, then the 100 distinct inputs are resampled 10,000 times. Percentile 95% CIs condition on these fitted models and are exploratory, with no multiplicity adjustment. The [summary table](../report/tables/shapley_summary.csv) records reference minus comparator; blank contrasts denote a self-comparison or an unavailable reference.

---

## 5. Reproduction

Use the existing setup and two UCI downloads from [`EXACT_SUBSETS.md`](EXACT_SUBSETS.md#5-reproduction). From the repository root, run:

```bash
.venv/bin/python -m pytest -q tests/test_exact_subsets.py tests/test_shapley.py
.venv/bin/python scripts/analyze_shapley.py
```

The runner ([`scripts/analyze_shapley.py`](../scripts/analyze_shapley.py)) checks the splits, feature order, scaling, point IDs and archived metrics. Its per-input results ([`runs/shapley/per_point.csv`](../runs/shapley/per_point.csv)) contain methods with available vectors. The attribution table ([`runs/shapley/attributions.csv`](../runs/shapley/attributions.csv)) gives each Shapley vector in dataset feature order ([`src/data/datasets.py`](../src/data/datasets.py)) and the full-minus-empty logit. The tests ([`tests/test_shapley.py`](../tests/test_shapley.py)) check Shapley against all permutations on a small problem, verify interaction sharing, and compare the absolute-error optimum with brute-force search. Run environment: [`runs/shapley/environment.json`](../runs/shapley/environment.json).
