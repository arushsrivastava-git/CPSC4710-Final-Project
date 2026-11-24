# surrogate_v0_ablation_stage3_ck0: paired differences vs `default`

Mean of (config - reference) over all (dataset, point) pairs, 95% bootstrap CI over pairs. Positive = better for R^2/gcos, negative = better for grad rel err.

| config | dR^2 [95% CI] | dgcos [95% CI] | dgrad rel err [95% CI] | dpath R^2 | dpath gcos | time x |
|---|---|---|---|---|---|---|
| `stage2_winner` | +0.0055 [+0.0037, +0.0074] | +0.0136 [+0.0102, +0.0171] | -0.0350 [-0.0427, -0.0272] | +0.230 | +0.037 | 1.38 |
