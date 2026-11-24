Macro-average over datasets, per trained ResNet (checkpoint) seed. Point sets differ between seeds when n_points differs.

| surrogate | seed 0 R^2 | seed 0 grad cos | seed 1 R^2 | seed 1 grad cos | seed 2 R^2 | seed 2 grad cos |
|---|---|---|---|---|---|---|
| Linear (LIME-style) | 0.7627 | 0.7503 | 0.7239 | 0.7109 | 0.7337 | 0.7243 |
| V0 (output only) | 0.9922 | 0.9803 | 0.9866 | 0.9726 | 0.9923 | 0.9814 |
| V1 (Sobolev) | 0.9983 | 0.9942 | 0.9967 | 0.9907 | 0.9986 | 0.9953 |
| V2 (cosine grad) | 0.9980 | 0.9939 | 0.9962 | 0.9899 | 0.9984 | 0.9950 |
| V3 (Sobolev+MMD) | 0.9983 | 0.9941 | 0.9966 | 0.9906 | 0.9986 | 0.9952 |
