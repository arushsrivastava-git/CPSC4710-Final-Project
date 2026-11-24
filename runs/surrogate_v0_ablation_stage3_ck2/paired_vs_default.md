# surrogate_v0_ablation_stage3_ck2: paired differences vs `default`

Mean of (config - reference) over all (dataset, point) pairs, 95% bootstrap CI over pairs. Positive = better for R^2/gcos, negative = better for grad rel err.

| config | dR^2 [95% CI] | dgcos [95% CI] | dgrad rel err [95% CI] | dpath R^2 | dpath gcos | time x |
|---|---|---|---|---|---|---|
| `stage2_winner` | +0.0049 [+0.0034, +0.0066] | +0.0124 [+0.0093, +0.0156] | -0.0352 [-0.0428, -0.0278] | +0.075 | +0.022 | 1.36 |
