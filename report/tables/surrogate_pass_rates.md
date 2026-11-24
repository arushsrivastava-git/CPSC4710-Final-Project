Share of test points passing each threshold (checkpoint seed 0).

| dataset | surrogate | pass gate | pass strict gate | R^2 < 0.9 | grad cos < 0.8 | class agree < 0.95 | worst-5% grad cos (mean) | min grad cos |
|---|---|---|---|---|---|---|---|---|
| Breast Cancer | Linear (LIME-style) | 0.884 | 0.558 | 0.116 | 0.000 | 0.000 | 0.969 | 0.964 |
| Breast Cancer | V0 (output only) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.999 | 0.999 |
| Breast Cancer | V1 (Sobolev) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| Breast Cancer | V2 (cosine grad) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| Breast Cancer | V3 (Sobolev+MMD) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| Spambase | Linear (LIME-style) | 1.000 | 0.610 | 0.000 | 0.000 | 0.000 | 0.974 | 0.973 |
| Spambase | V0 (output only) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.999 | 0.999 |
| Spambase | V1 (Sobolev) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| Spambase | V2 (cosine grad) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| Spambase | V3 (Sobolev+MMD) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| MAGIC | Linear (LIME-style) | 0.010 | 0.000 | 0.990 | 0.900 | 0.810 | 0.138 | 0.004 |
| MAGIC | V0 (output only) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.972 | 0.966 |
| MAGIC | V1 (Sobolev) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.995 | 0.994 |
| MAGIC | V2 (cosine grad) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.995 | 0.995 |
| MAGIC | V3 (Sobolev+MMD) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.994 | 0.993 |
| Covertype | Linear (LIME-style) | 0.000 | 0.000 | 1.000 | 0.950 | 0.830 | 0.267 | 0.191 |
| Covertype | V0 (output only) | 1.000 | 0.800 | 0.000 | 0.000 | 0.310 | 0.871 | 0.866 |
| Covertype | V1 (Sobolev) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.961 | 0.960 |
| Covertype | V2 (cosine grad) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.957 | 0.956 |
| Covertype | V3 (Sobolev+MMD) | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.960 | 0.959 |
