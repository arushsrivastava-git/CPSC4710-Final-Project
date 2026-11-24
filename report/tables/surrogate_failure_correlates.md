Spearman correlation across test points between the surrogate's grad cos and point properties (checkpoint seed 0). A negative value with 'target gradient norm' would mean steeper regions are harder.

| surrogate | dataset | Spearman(grad cos, linear-fit R^2 (smaller = more nonlinear)) | Spearman(grad cos, |target logit at x0|) | Spearman(grad cos, mean target gradient norm) | Spearman(grad cos, target logit std in cloud) |
|---|---|---|---|---|---|
| V0 (output only) | Breast Cancer | 0.20 | -0.36 | 0.54 | 0.53 |
| V0 (output only) | Spambase | 0.60 | 0.24 | -0.13 | -0.13 |
| V0 (output only) | MAGIC | 0.03 | 0.65 | -0.70 | -0.73 |
| V0 (output only) | Covertype | 0.58 | 0.60 | 0.22 | 0.60 |
| V1 (Sobolev) | Breast Cancer | 0.44 | -0.26 | 0.39 | 0.38 |
| V1 (Sobolev) | Spambase | 0.53 | -0.08 | 0.11 | 0.11 |
| V1 (Sobolev) | MAGIC | 0.09 | 0.63 | -0.70 | -0.74 |
| V1 (Sobolev) | Covertype | 0.59 | 0.61 | 0.26 | 0.63 |
| V2 (cosine grad) | Breast Cancer | 0.12 | -0.38 | 0.58 | 0.56 |
| V2 (cosine grad) | Spambase | 0.27 | -0.16 | 0.27 | 0.27 |
| V2 (cosine grad) | MAGIC | 0.15 | 0.64 | -0.66 | -0.68 |
| V2 (cosine grad) | Covertype | 0.59 | 0.61 | 0.25 | 0.63 |
| V3 (Sobolev+MMD) | Breast Cancer | 0.63 | -0.01 | 0.16 | 0.15 |
| V3 (Sobolev+MMD) | Spambase | 0.64 | 0.08 | -0.07 | -0.07 |
| V3 (Sobolev+MMD) | MAGIC | 0.10 | 0.66 | -0.72 | -0.75 |
| V3 (Sobolev+MMD) | Covertype | 0.59 | 0.61 | 0.26 | 0.63 |
