# How close are explanation rankings to the best feature choices?

The [baseline report](../report/BASELINE_REPORT.md#11-implications-for-the-project-and-recommended-next-steps) suggested that direct Integrated Gradients (IG) might already be near the ceiling on fid⁺ and fid⁻. We tested this explanation for the small differences between methods in RQ2. **All four methods average roughly three logits from the best attainable ranking on both datasets.** The choice of which features count as important also changes how we should interpret a good score.

## How much room is there to improve?

Each row gives the mean gap to the best single ranking for that metric, in logits. Zero means the ranking reaches the optimum. We used the same 100 inputs per dataset across three GELU ResNet seeds. V0 matches target outputs, V1 also matches gradients, and the linear baseline uses ridge regression at σ = 0.5.

| Dataset | Metric | LIME-linear | V0 IG | V1 IG | Direct IG |
|---|---|---:|---:|---:|---:|
| MAGIC | Remove top k (fid⁺) | 3.32 | 3.14 | 3.18 | 3.20 |
| MAGIC | Keep top k (fid⁻) | 3.26 | 3.19 | 3.13 | 3.14 |
| Covertype | Remove top k (fid⁺) | 3.00 | 2.98 | 2.96 | 2.90 |
| Covertype | Keep top k (fid⁻) | 3.07 | 3.09 | 3.08 | 3.04 |

On MAGIC, V1 reduced the fid⁺ gap relative to LIME by 0.13 logits (95% interval −0.08 to 0.35). On Covertype the reduction was 0.03 (−0.11 to 0.18). All paired intervals comparing V1 with the other methods on these two metrics include zero. The exact benchmark gives the differences a scale. Subtracting the same optimum for both methods preserves their paired differences. [Three-seed comparisons](../report/tables/exact_subsets.csv)

![Mean distance from the best same-size subset for each method, with the largest gaps generally at intermediate subset sizes](../report/figures/exact_subsets.png)

*Seed 0, 100 inputs per dataset. Lower is better. Each size k has its own optimum here. On MAGIC, removing the top two features leaves V1 about 3.04 logits from the optimum and LIME about 4.13. Their gaps nearly coincide at k = 9.* [Values by subset size](../report/tables/exact_subsets_by_k.csv)

## Does a better sufficiency score preserve the prediction?

The project ranks features by absolute attribution. A feature with a large negative contribution can therefore rank first even when the model predicts the positive class. We tried sorting the same attributions by their signed contribution toward the predicted class, using `sign(f(x)) × attribution`. This changes only the ordering.

On Covertype, that change improved V1's signed fid⁻ by **1.08 logits** (95% interval 0.72 to 1.45). Yet the average absolute change in the target logit increased by **0.49** (0.25 to 0.73). The same trade-off appeared for all four methods on Covertype.

| V1 IG, seed 0 | Magnitude order | Support order |
|---|---:|---:|
| MAGIC, gap to best fid⁻ subset | 3.54 | 3.09 |
| MAGIC, absolute logit change after keeping top k | 1.63 | 2.88 |
| Covertype, gap to best fid⁻ subset | 3.29 | 2.20 |
| Covertype, absolute logit change after keeping top k | 1.72 | 2.21 |

For example, if the original logit is +2, keeping features that produce +5 scores −3 on fid⁻. Keeping features that reproduce +2 scores 0. The signed metric favors the first subset, even though the second exactly preserves the score. This explains why small fid⁻ values alone give limited evidence of score preservation. We take the absolute value **before** averaging over k so overshoots and drops cannot cancel. [Ordering comparison and intervals](../report/tables/exact_subsets_ordering.csv)

## How the exact benchmarks work

For each input and target seed, we evaluated every one of the 1,024 subsets of ten features in one batch, for 614,400 masked inputs in total. Features outside the retained set take their training means. Reversing the mask gives the removal score from the same batch. We follow the [project definitions](../src/metrics/faithfulness.py) and average over k = 1 through 9.

- **Best subset at each size.** Independently maximize the signed drop when removing k features (fid⁺) or minimize it when keeping k features (fid⁻). A different set may win at each k.
- **Best single ranking.** A ranking must keep its first feature when adding the second. We use dynamic programming to find the best sequence of nested subsets for each objective separately. For each subset S, add its score to the best cumulative score among sets formed by deleting one element of S. Start at zero for the empty set, take the best cumulative score at size nine and divide by nine. We maximize fid⁺ and the negative of fid⁻. This takes O(d × 2ᵈ) transitions per input.

Allowing independent subsets improves the optimum by only 0.10–0.14 logits on average across the four dataset/metric combinations. The constraint of a single ordering accounts for little of the observed gap. [Per-input optima](../runs/exact_subsets/per_point.csv)

The three-seed comparison uses the [archived per-input scores](../runs/surrogate_explainers_multiseed/per_point.csv). We average paired differences across seeds within each input, then bootstrap the 100 inputs 10,000 times for percentile 95% intervals. These exploratory intervals condition on the fitted models and have no multiple-comparison adjustment. The by-size and reordering analyses use seed 0, the seed with archived V0/V1 vectors. We verified all 800 seed-0 method/input pairs against their archived fid⁺ and fid⁻ averages within 0.0001 logits.

The optima describe this specific masking rule. Mean replacement can create unrealistic feature combinations, and optimizing a signed score can reward stronger predictions. These bounds measure how far an explanation is from optimizing the chosen metric. Causal feature importance requires different evidence.

## Reproduce

From the repository root, install [requirements](../requirements.txt) in a Python virtual environment and place the two [UCI data files](DATA.md) in `data/`. The run uses the committed ResNet checkpoints, baseline and surrogate attribution archives, and multi-seed scores. It requires no surrogate training.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
curl -L --fail https://archive.ics.uci.edu/ml/machine-learning-databases/magic/magic04.data -o data/magic04.data
curl -L --fail https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz -o data/covtype.data.gz
.venv/bin/python -m pytest -q tests/test_exact_subsets.py
.venv/bin/python scripts/analyze_exact_subsets.py
```

The [runner](../scripts/analyze_exact_subsets.py) regenerates the tables and figure linked above and records the [environment](../runs/exact_subsets/environment.json). The [tests](../tests/test_exact_subsets.py) compare the [optimizer](../src/metrics/exact_subsets.py) with all 24 rankings of a four-feature interaction model and include a case where the best singleton and pair are disjoint.
