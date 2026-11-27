Decision D8 validation: Spambase feature skewness and linear reference performance without vs with log1p.

| preprocessing | median |skew| | p90 |skew| | max |skew| | best C (val AUC) | val AUC | test accuracy | test AUC |
|---|---|---|---|---|---|---|---|
| raw + standardize | 8.2064 | 18.4958 | 38.7911 | 1.0000 | 0.9676 | 0.9276 | 0.9646 |
| log1p + standardize | 4.3516 | 9.1831 | 17.3034 | 0.0100 | 0.9775 | 0.9508 | 0.9784 |
