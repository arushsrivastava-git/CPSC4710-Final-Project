# Exact Feature-Subset Benchmarks: How Close Are Explanation Rankings to the Best Feature Choices?

Scope: testing the [baseline report's](../report/BASELINE_REPORT.md#11-implications-for-the-project-and-recommended-next-steps) suggestion that `Direct IG` might already be near the ceiling on `fid⁺` and `fid⁻`, as an explanation for the small differences between methods in RQ2. Every method is compared with the exact optimum over all 1,024 subsets of the ten features (MAGIC and Covertype, 100 inputs per dataset, 3 GELU ResNet seeds). **All four methods average roughly three logits from the best attainable ranking on both datasets.** The choice of which features count as important also changes how a good score should be interpreted.

- Code: [`scripts/analyze_exact_subsets.py`](../scripts/analyze_exact_subsets.py), [`src/metrics/exact_subsets.py`](../src/metrics/exact_subsets.py), [`src/metrics/faithfulness.py`](../src/metrics/faithfulness.py). Tests: [`tests/test_exact_subsets.py`](../tests/test_exact_subsets.py).
- Tables: [`exact_subsets.csv`](../report/tables/exact_subsets.csv), [`exact_subsets_by_k.csv`](../report/tables/exact_subsets_by_k.csv), [`exact_subsets_ordering.csv`](../report/tables/exact_subsets_ordering.csv).
- Figure: [`exact_subsets.png`](../report/figures/exact_subsets.png).
- Raw run outputs: `runs/exact_subsets/{per_point.csv, environment.json}`.

---

## 1. How Much Room Is There to Improve?

Each row gives the mean gap to the best single ranking for that metric, in logits (`0` means the ranking reaches the optimum), over the same 100 inputs per dataset across 3 GELU ResNet seeds. `V0` matches target outputs, `V1` also matches gradients, and the linear baseline is ridge regression at `σ = 0.5`. Three-seed comparisons: [`exact_subsets.csv`](../report/tables/exact_subsets.csv).

| dataset | metric | LIME-linear | V0 IG | V1 IG | Direct IG |
|---|---|---|---|---|---|
| MAGIC | fid⁺ (remove top k) | 3.32 | 3.14 | 3.18 | 3.20 |
| MAGIC | fid⁻ (keep top k) | 3.26 | 3.19 | 3.13 | 3.14 |
| Covertype | fid⁺ (remove top k) | 3.00 | 2.98 | 2.96 | 2.90 |
| Covertype | fid⁻ (keep top k) | 3.07 | 3.09 | 3.08 | 3.04 |

- **`V1` vs `LIME-linear`:** On MAGIC, `V1` reduces the `fid⁺` gap relative to LIME by `0.13` logits (95% CI `[-0.08, 0.35]`). On Covertype the reduction is `0.03` (`[-0.11, 0.18]`).
- **Paired comparisons:** All paired CIs comparing `V1` with the other methods on these two metrics include zero.

**Takeaway:** The exact benchmark gives the small differences between methods a scale. Subtracting the same optimum for both methods preserves their paired differences.

![Mean distance from the best same-size subset by subset size](../report/figures/exact_subsets.png)

*Figure 1. Mean distance from the best same-size subset for each method, with the largest gaps generally at intermediate subset sizes (seed 0, 100 inputs per dataset; lower is better). Each size `k` has its own optimum here. On MAGIC, removing the top two features leaves `V1` about `3.04` logits from the optimum and LIME about `4.13`; their gaps nearly coincide at `k = 9`. Values by size: [`exact_subsets_by_k.csv`](../report/tables/exact_subsets_by_k.csv).*

---

## 2. Does a Better Sufficiency Score Preserve the Prediction?

The project ranks features by absolute attribution, so a feature with a large negative contribution can rank first even when the model predicts the positive class. Sorting the same attributions by their signed contribution toward the predicted class, `sign(f(x)) × attribution`, changes only the ordering.

On Covertype, that change improves `V1`'s signed `fid⁻` by **`1.08` logits** (95% CI `[0.72, 1.45]`), yet the average absolute change in the target logit increases by **`0.49`** (`[0.25, 0.73]`). The same trade-off appears for all four methods on Covertype.

| dataset | quantity (`V1 IG`, seed 0) | magnitude order | support order |
|---|---|---|---|
| MAGIC | gap to best fid⁻ subset | 3.54 | 3.09 |
| MAGIC | absolute logit change after keeping top k | 1.63 | 2.88 |
| Covertype | gap to best fid⁻ subset | 3.29 | 2.20 |
| Covertype | absolute logit change after keeping top k | 1.72 | 2.21 |

- **Worked example:** If the original logit is `+2`, keeping features that produce `+5` scores `-3` on `fid⁻`, while keeping features that reproduce `+2` scores `0`. The signed metric favors the first subset even though the second exactly preserves the score, so small `fid⁻` values alone give limited evidence of score preservation.
- **Averaging order:** The absolute value is taken **before** averaging over `k`, so overshoots and drops cannot cancel. Ordering comparison and intervals: [`exact_subsets_ordering.csv`](../report/tables/exact_subsets_ordering.csv).

**Follow-up:** [`SHAPLEY_SUFFICIENCY.md`](SHAPLEY_SUFFICIENCY.md) extends this check to a fifth explanation method and computes the best possible ranking for preserving the original score.

---

## 3. How the Exact Benchmarks Work

For each input and target seed, every one of the 1,024 subsets of ten features is evaluated in one batch, for 614,400 masked inputs in total. Features outside the retained set take their training means, and reversing the mask gives the removal score from the same batch. Definitions follow [`src/metrics/faithfulness.py`](../src/metrics/faithfulness.py), averaged over `k = 1` through `9`.

- **Best subset at each size:** Independently maximize the signed drop when removing `k` features (`fid⁺`) or minimize it when keeping `k` features (`fid⁻`). A different set may win at each `k`.
- **Best single ranking:** A ranking must keep its first feature when adding the second, so dynamic programming finds the best sequence of nested subsets for each objective separately. For each subset `S`, add its score to the best cumulative score among sets formed by deleting one element of `S`. Start at zero for the empty set, take the best cumulative score at size nine and divide by nine. `fid⁺` and the negative of `fid⁻` are maximized. This takes `O(d × 2ᵈ)` transitions per input.
- **Cost of the single-ranking constraint:** Allowing independent subsets improves the optimum by only `0.10–0.14` logits on average across the four dataset/metric combinations, so the constraint of a single ordering accounts for little of the observed gap. Per-input optima: [`runs/exact_subsets/per_point.csv`](../runs/exact_subsets/per_point.csv).
- **Three-seed comparison:** Uses the [archived per-input scores](../runs/surrogate_explainers_multiseed/per_point.csv). Paired differences are averaged across seeds within each input, then the 100 inputs are bootstrapped 10,000 times for percentile 95% CIs.
- **Seed-0 analyses:** The by-size and reordering analyses use seed 0, the seed with archived `V0`/`V1` vectors. All 800 seed-0 method/input pairs were verified against their archived `fid⁺` and `fid⁻` averages within `0.0001` logits.

---

## 4. Caveats

1. **Specific to this masking rule:** The optima describe the training-mean replacement rule used throughout the project. Mean replacement can create unrealistic feature combinations, and optimizing a signed score can reward stronger predictions. These bounds measure how far an explanation is from optimizing the chosen metric; causal feature importance requires different evidence.
2. **Exploratory intervals:** The bootstrap CIs condition on the fitted models and have no multiple-comparison adjustment.
3. **By-size and reordering results use seed 0 only:** Seed 0 is the only seed with archived `V0`/`V1` attribution vectors, so the three-seed comparison relies on archived per-input scores instead.

---

## 5. Reproduction

From the repository root, install [`requirements.txt`](../requirements.txt) in a Python virtual environment and place the two UCI data files ([`DATA.md`](DATA.md)) in `data/`. The run uses the committed ResNet checkpoints, baseline and surrogate attribution archives, and multi-seed scores, and requires no surrogate training.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
curl -L --fail https://archive.ics.uci.edu/ml/machine-learning-databases/magic/magic04.data -o data/magic04.data
curl -L --fail https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz -o data/covtype.data.gz
.venv/bin/python -m pytest -q tests/test_exact_subsets.py
.venv/bin/python scripts/analyze_exact_subsets.py
```

The runner ([`scripts/analyze_exact_subsets.py`](../scripts/analyze_exact_subsets.py)) regenerates the tables and figure linked above and records the environment in [`runs/exact_subsets/environment.json`](../runs/exact_subsets/environment.json). The tests ([`tests/test_exact_subsets.py`](../tests/test_exact_subsets.py)) compare the optimizer ([`src/metrics/exact_subsets.py`](../src/metrics/exact_subsets.py)) with all 24 rankings of a four-feature interaction model and include a case where the best singleton and pair are disjoint.
