# surrogate_v0_ablation_stage3_ck1: paired differences vs `default`

Mean of (config - reference) over all (dataset, point) pairs, 95% bootstrap CI over pairs. Positive = better for R^2/gcos, negative = better for grad rel err.

| config | dR^2 [95% CI] | dgcos [95% CI] | dgrad rel err [95% CI] | dpath R^2 | dpath gcos | time x |
|---|---|---|---|---|---|---|
| `stage2_winner` | +0.0063 [+0.0041, +0.0086] | +0.0126 [+0.0093, +0.0162] | -0.0346 [-0.0419, -0.0272] | +0.222 | +0.023 | 1.48 |
