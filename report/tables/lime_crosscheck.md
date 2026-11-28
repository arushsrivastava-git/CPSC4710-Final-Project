| dataset | method | fid_plus | fid_minus | infidelity | spearman_vs_ours | spearman_vs_ig |
|---|---|---|---|---|---|---|
| Breast Cancer | Ours (uniform ridge, σ=0.5) | 3.769 | 0.443 | 0.465 | 1.000 | 0.891 |
| Breast Cancer | Proximity-weighted ridge (σ=0.5) | 3.762 | 0.445 | 0.469 | 1.000 | 0.891 |
| Breast Cancer | Official lime package (prob) | 3.794 | 0.365 | 3.929 | 0.889 | 0.922 |
| Breast Cancer | Official lime weights direct | 3.456 | 0.546 | 4.711 | 0.625 | 0.640 |
| Spambase | Ours (uniform ridge, σ=0.5) | 3.748 | 0.207 | 0.550 | 1.000 | 0.930 |
| Spambase | Proximity-weighted ridge (σ=0.5) | 3.747 | 0.207 | 0.552 | 1.000 | 0.930 |
| Spambase | Official lime package (prob) | 3.849 | 0.179 | 5.066 | 0.896 | 0.935 |
| Spambase | Official lime weights direct | 3.139 | 0.660 | 5.709 | 0.683 | 0.727 |
| MAGIC | Ours (uniform ridge, σ=0.5) | 4.310 | 0.902 | 44.053 | 1.000 | 0.632 |
| MAGIC | Proximity-weighted ridge (σ=0.5) | 4.372 | 0.866 | 43.761 | 0.989 | 0.633 |
| MAGIC | Official lime package (prob) | 4.812 | 0.895 | 22.190 | 0.702 | 0.682 |
| MAGIC | Official lime weights direct | 4.562 | 1.430 | 22.613 | 0.542 | 0.479 |
| Covertype | Ours (uniform ridge, σ=0.5) | 4.371 | 1.277 | 14.006 | 1.000 | 0.577 |
| Covertype | Proximity-weighted ridge (σ=0.5) | 4.340 | 1.310 | 14.040 | 0.985 | 0.570 |
| Covertype | Official lime package (prob) | 4.326 | 1.291 | 25.012 | 0.743 | 0.546 |
| Covertype | Official lime weights direct | 4.532 | 1.700 | 25.547 | 0.482 | 0.199 |
