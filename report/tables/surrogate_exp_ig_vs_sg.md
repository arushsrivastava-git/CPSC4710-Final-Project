Paired test of IG(g) vs SmoothGrad×input(g) on the same surrogates. Tests whether low path_gcos hurts IG relative to local SG×in.

| dataset | variant | metric | IG mean | SG×in mean | mean diff [95% CI] | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| Breast Cancer | V0 | fid+ (IG - SG×in) | 3.89 | 3.79 | 0.094 [0.042, 0.149] | 0.00109 |
| Breast Cancer | V0 | fid- (IG - SG×in) | 0.405 | 0.453 | -0.048 [-0.076, -0.020] | 0.000604 |
| Breast Cancer | V0 | infidelity (IG - SG×in) | 0.322 | 0.659 | -0.337 [-0.434, -0.253] | 3.19e-11 |
| Breast Cancer | V0 | input-free Spearman vs Direct IG (IG - SG×in) | 0.953 | 0.854 | 0.098 [0.082, 0.115] | 2.91e-14 |
| Breast Cancer | V0 | sign agree IG top-5 (IG - SG×in) | 1 | 1 | 0.000 [0.000, 0.000] | 1 |
| Breast Cancer | V1 | fid+ (IG - SG×in) | 3.91 | 3.78 | 0.126 [0.065, 0.188] | 0.00025 |
| Breast Cancer | V1 | fid- (IG - SG×in) | 0.4 | 0.458 | -0.058 [-0.093, -0.024] | 0.000296 |
| Breast Cancer | V1 | infidelity (IG - SG×in) | 0.512 | 0.667 | -0.156 [-0.285, -0.033] | 0.00483 |
| Breast Cancer | V1 | input-free Spearman vs Direct IG (IG - SG×in) | 0.974 | 0.851 | 0.123 [0.104, 0.143] | 5.03e-15 |
| Breast Cancer | V1 | sign agree IG top-5 (IG - SG×in) | 1 | 1 | 0.000 [0.000, 0.000] | 1 |
| Breast Cancer | V2 | fid+ (IG - SG×in) | 3.9 | 3.78 | 0.119 [0.060, 0.180] | 0.000337 |
| Breast Cancer | V2 | fid- (IG - SG×in) | 0.399 | 0.458 | -0.059 [-0.092, -0.027] | 0.000391 |
| Breast Cancer | V2 | infidelity (IG - SG×in) | 0.433 | 0.668 | -0.235 [-0.348, -0.129] | 3.74e-05 |
| Breast Cancer | V2 | input-free Spearman vs Direct IG (IG - SG×in) | 0.974 | 0.851 | 0.123 [0.104, 0.142] | 5.21e-15 |
| Breast Cancer | V2 | sign agree IG top-5 (IG - SG×in) | 1 | 1 | 0.000 [0.000, 0.000] | 1 |
| Breast Cancer | V3 | fid+ (IG - SG×in) | 3.91 | 3.78 | 0.128 [0.068, 0.188] | 0.000184 |
| Breast Cancer | V3 | fid- (IG - SG×in) | 0.395 | 0.458 | -0.063 [-0.097, -0.031] | 0.000175 |
| Breast Cancer | V3 | infidelity (IG - SG×in) | 0.505 | 0.667 | -0.162 [-0.290, -0.038] | 0.00416 |
| Breast Cancer | V3 | input-free Spearman vs Direct IG (IG - SG×in) | 0.974 | 0.851 | 0.123 [0.105, 0.143] | 3.33e-15 |
| Breast Cancer | V3 | sign agree IG top-5 (IG - SG×in) | 1 | 1 | 0.000 [0.000, 0.000] | 1 |
| Spambase | V0 | fid+ (IG - SG×in) | 3.69 | 3.61 | 0.079 [0.022, 0.136] | 0.00836 |
| Spambase | V0 | fid- (IG - SG×in) | 0.153 | 0.177 | -0.024 [-0.042, -0.007] | 0.00106 |
| Spambase | V0 | infidelity (IG - SG×in) | 0.234 | 0.686 | -0.452 [-0.562, -0.352] | 1.47e-16 |
| Spambase | V0 | input-free Spearman vs Direct IG (IG - SG×in) | 0.968 | 0.879 | 0.089 [0.076, 0.102] | 9.89e-18 |
| Spambase | V0 | sign agree IG top-5 (IG - SG×in) | 1 | 0.994 | 0.006 [0.000, 0.014] | 0.0833 |
| Spambase | V1 | fid+ (IG - SG×in) | 3.7 | 3.61 | 0.088 [0.031, 0.148] | 0.00589 |
| Spambase | V1 | fid- (IG - SG×in) | 0.147 | 0.179 | -0.032 [-0.049, -0.015] | 0.000354 |
| Spambase | V1 | infidelity (IG - SG×in) | 0.326 | 0.704 | -0.378 [-0.498, -0.259] | 2.81e-12 |
| Spambase | V1 | input-free Spearman vs Direct IG (IG - SG×in) | 0.987 | 0.876 | 0.111 [0.096, 0.127] | 3.9e-18 |
| Spambase | V1 | sign agree IG top-5 (IG - SG×in) | 1 | 0.994 | 0.006 [0.000, 0.014] | 0.0833 |
| Spambase | V2 | fid+ (IG - SG×in) | 3.69 | 3.61 | 0.076 [0.022, 0.134] | 0.00862 |
| Spambase | V2 | fid- (IG - SG×in) | 0.148 | 0.179 | -0.031 [-0.049, -0.014] | 0.000216 |
| Spambase | V2 | infidelity (IG - SG×in) | 0.256 | 0.705 | -0.449 [-0.561, -0.344] | 2.04e-15 |
| Spambase | V2 | input-free Spearman vs Direct IG (IG - SG×in) | 0.985 | 0.877 | 0.108 [0.093, 0.124] | 4.81e-18 |
| Spambase | V2 | sign agree IG top-5 (IG - SG×in) | 1 | 0.994 | 0.006 [0.000, 0.014] | 0.0833 |
| Spambase | V3 | fid+ (IG - SG×in) | 3.7 | 3.61 | 0.091 [0.031, 0.151] | 0.0071 |
| Spambase | V3 | fid- (IG - SG×in) | 0.146 | 0.179 | -0.032 [-0.049, -0.016] | 0.000477 |
| Spambase | V3 | infidelity (IG - SG×in) | 0.329 | 0.703 | -0.375 [-0.494, -0.261] | 1.81e-12 |
| Spambase | V3 | input-free Spearman vs Direct IG (IG - SG×in) | 0.987 | 0.876 | 0.110 [0.095, 0.126] | 4.81e-18 |
| Spambase | V3 | sign agree IG top-5 (IG - SG×in) | 1 | 0.994 | 0.006 [0.000, 0.014] | 0.0833 |
| MAGIC | V0 | fid+ (IG - SG×in) | 3.92 | 3.72 | 0.200 [-0.085, 0.486] | 0.164 |
| MAGIC | V0 | fid- (IG - SG×in) | 0.72 | 0.895 | -0.175 [-0.519, 0.113] | 0.247 |
| MAGIC | V0 | infidelity (IG - SG×in) | 11.9 | 44.8 | -32.876 [-40.632, -25.611] | 5.78e-16 |
| MAGIC | V0 | input-free Spearman vs Direct IG (IG - SG×in) | 0.843 | 0.567 | 0.276 [0.234, 0.319] | 2.53e-16 |
| MAGIC | V0 | sign agree IG top-5 (IG - SG×in) | 0.962 | 0.646 | 0.316 [0.262, 0.370] | 9.51e-14 |
| MAGIC | V1 | fid+ (IG - SG×in) | 3.84 | 3.74 | 0.096 [-0.239, 0.428] | 0.405 |
| MAGIC | V1 | fid- (IG - SG×in) | 0.542 | 0.783 | -0.242 [-0.598, 0.096] | 0.014 |
| MAGIC | V1 | infidelity (IG - SG×in) | 12 | 44.9 | -32.880 [-40.658, -25.420] | 2.47e-16 |
| MAGIC | V1 | input-free Spearman vs Direct IG (IG - SG×in) | 0.912 | 0.569 | 0.342 [0.299, 0.387] | 3.98e-17 |
| MAGIC | V1 | sign agree IG top-5 (IG - SG×in) | 0.986 | 0.638 | 0.348 [0.292, 0.404] | 3.18e-14 |
| MAGIC | V2 | fid+ (IG - SG×in) | 3.77 | 3.74 | 0.025 [-0.310, 0.346] | 0.437 |
| MAGIC | V2 | fid- (IG - SG×in) | 0.561 | 0.784 | -0.224 [-0.531, 0.071] | 0.0573 |
| MAGIC | V2 | infidelity (IG - SG×in) | 11.7 | 44.9 | -33.170 [-41.146, -25.585] | 2.47e-16 |
| MAGIC | V2 | input-free Spearman vs Direct IG (IG - SG×in) | 0.92 | 0.572 | 0.348 [0.305, 0.390] | 2.09e-17 |
| MAGIC | V2 | sign agree IG top-5 (IG - SG×in) | 0.992 | 0.638 | 0.354 [0.300, 0.410] | 3.11e-14 |
| MAGIC | V3 | fid+ (IG - SG×in) | 3.81 | 3.75 | 0.056 [-0.260, 0.380] | 0.765 |
| MAGIC | V3 | fid- (IG - SG×in) | 0.541 | 0.777 | -0.236 [-0.544, 0.061] | 0.00992 |
| MAGIC | V3 | infidelity (IG - SG×in) | 11.8 | 44.9 | -33.102 [-41.247, -25.791] | 4.48e-16 |
| MAGIC | V3 | input-free Spearman vs Direct IG (IG - SG×in) | 0.916 | 0.57 | 0.346 [0.302, 0.390] | 3.33e-17 |
| MAGIC | V3 | sign agree IG top-5 (IG - SG×in) | 0.988 | 0.638 | 0.350 [0.294, 0.406] | 3.17e-14 |
| Covertype | V0 | fid+ (IG - SG×in) | 4.26 | 4.05 | 0.211 [-0.032, 0.463] | 0.177 |
| Covertype | V0 | fid- (IG - SG×in) | 0.954 | 1.12 | -0.161 [-0.442, 0.101] | 0.534 |
| Covertype | V0 | infidelity (IG - SG×in) | 11.3 | 16 | -4.710 [-8.162, -1.539] | 0.000176 |
| Covertype | V0 | input-free Spearman vs Direct IG (IG - SG×in) | 0.682 | 0.504 | 0.178 [0.109, 0.249] | 1.72e-06 |
| Covertype | V0 | sign agree IG top-5 (IG - SG×in) | 0.928 | 0.814 | 0.114 [0.072, 0.158] | 8.44e-06 |
| Covertype | V1 | fid+ (IG - SG×in) | 4.26 | 4.09 | 0.170 [-0.069, 0.420] | 0.258 |
| Covertype | V1 | fid- (IG - SG×in) | 0.897 | 1.1 | -0.200 [-0.480, 0.073] | 0.209 |
| Covertype | V1 | infidelity (IG - SG×in) | 10.7 | 16 | -5.242 [-8.223, -2.478] | 1.39e-05 |
| Covertype | V1 | input-free Spearman vs Direct IG (IG - SG×in) | 0.745 | 0.5 | 0.245 [0.180, 0.312] | 1.12e-10 |
| Covertype | V1 | sign agree IG top-5 (IG - SG×in) | 0.95 | 0.814 | 0.136 [0.098, 0.176] | 1.16e-08 |
| Covertype | V2 | fid+ (IG - SG×in) | 4.36 | 4.08 | 0.288 [0.038, 0.552] | 0.119 |
| Covertype | V2 | fid- (IG - SG×in) | 0.908 | 1.1 | -0.190 [-0.442, 0.069] | 0.0555 |
| Covertype | V2 | infidelity (IG - SG×in) | 10.1 | 16 | -5.983 [-9.258, -2.924] | 2.64e-06 |
| Covertype | V2 | input-free Spearman vs Direct IG (IG - SG×in) | 0.755 | 0.506 | 0.249 [0.183, 0.318] | 4.08e-11 |
| Covertype | V2 | sign agree IG top-5 (IG - SG×in) | 0.958 | 0.812 | 0.146 [0.106, 0.188] | 1.38e-08 |
| Covertype | V3 | fid+ (IG - SG×in) | 4.34 | 4.09 | 0.252 [0.014, 0.499] | 0.0807 |
| Covertype | V3 | fid- (IG - SG×in) | 0.978 | 1.09 | -0.114 [-0.419, 0.194] | 0.454 |
| Covertype | V3 | infidelity (IG - SG×in) | 11 | 16 | -5.032 [-8.332, -2.131] | 0.000225 |
| Covertype | V3 | input-free Spearman vs Direct IG (IG - SG×in) | 0.735 | 0.502 | 0.233 [0.167, 0.303] | 1.11e-09 |
| Covertype | V3 | sign agree IG top-5 (IG - SG×in) | 0.954 | 0.814 | 0.140 [0.100, 0.182] | 1.23e-08 |
