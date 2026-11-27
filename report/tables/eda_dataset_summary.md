Training-split summary across all four datasets (class balance, feature skewness, and correlated pairs).

| dataset | n_total | n_features | train / val / test | pos_rate (train/val/test) | log1p | median |skew| (raw) | max |skew| (raw) | median |skew| (preprocessed) | max |skew| (preprocessed) | pairs |r|>=0.90 | pairs |r|>=0.95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Breast Cancer | 569 | 30 | 397 / 86 / 86 | 0.373 / 0.372 / 0.372 | False | 1.47 | 5.57 | 1.47 | 5.57 | 22 | 15 |
| Spambase | 4601 | 57 | 3220 / 690 / 691 | 0.394 / 0.394 / 0.394 | True | 8.21 | 38.79 | 4.35 | 17.30 | 1 | 1 |
| MAGIC | 19020 | 10 | 13314 / 2853 / 2853 | 0.648 / 0.648 / 0.648 | False | 0.86 | 3.41 | 0.86 | 3.41 | 1 | 1 |
| Covertype | 20000 | 10 | 14000 / 3000 / 3000 | 0.428 / 0.428 / 0.428 | False | 0.92 | 1.95 | 0.92 | 1.95 | 0 | 0 |
