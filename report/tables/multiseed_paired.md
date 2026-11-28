| dataset | scope | metric | comparison (A - B) | mean diff [95% CI] | A better rate | p (Wilcoxon) | p (Holm) |
|---|---|---|---|---|---|---|---|
| MAGIC | pooled (3 seeds, n=300) | fid+ | V1 IG vs LIME-linear (σ=0.5) | 0.133 [-0.036, 0.297] | 57% | 0.0242 | 0.0726 |
| MAGIC | pooled (3 seeds, n=300) | fid+ | V1 IG vs V0 IG | -0.046 [-0.148, 0.051] | 47% | 0.879 | 0.879 |
| MAGIC | pooled (3 seeds, n=300) | fid+ | V1 IG vs Direct IG | 0.017 [-0.079, 0.107] | 42% | 0.27 | 0.54 |
| MAGIC | pooled (3 seeds, n=300) | fid+ | V0 IG vs LIME-linear (σ=0.5) | 0.179 [0.019, 0.337] | 57% | 0.00505 | 0.0202 |
| MAGIC | pooled (3 seeds, n=300) | fid- | V1 IG vs LIME-linear (σ=0.5) | -0.125 [-0.282, 0.018] | 53% | 0.106 | 0.424 |
| MAGIC | pooled (3 seeds, n=300) | fid- | V1 IG vs V0 IG | -0.058 [-0.151, 0.039] | 49% | 0.223 | 0.669 |
| MAGIC | pooled (3 seeds, n=300) | fid- | V1 IG vs Direct IG | -0.014 [-0.116, 0.078] | 40% | 0.886 | 0.886 |
| MAGIC | pooled (3 seeds, n=300) | fid- | V0 IG vs LIME-linear (σ=0.5) | -0.067 [-0.224, 0.074] | 51% | 0.315 | 0.669 |
| MAGIC | pooled (3 seeds, n=300) | infidelity | V1 IG vs LIME-linear (σ=0.5) | -25.561 [-28.983, -22.248] | 84% | 1.8e-38 | 7.22e-38 |
| MAGIC | pooled (3 seeds, n=300) | infidelity | V1 IG vs V0 IG | -0.062 [-0.456, 0.351] | 53% | 0.179 | 0.179 |
| MAGIC | pooled (3 seeds, n=300) | infidelity | V1 IG vs Direct IG | 0.471 [0.048, 0.877] | 42% | 4.94e-05 | 9.88e-05 |
| MAGIC | pooled (3 seeds, n=300) | infidelity | V0 IG vs LIME-linear (σ=0.5) | -25.499 [-29.014, -22.130] | 82% | 8.25e-38 | 2.48e-37 |
| MAGIC | pooled (3 seeds, n=300) | input-free Spearman | V1 IG vs LIME-linear (σ=0.5) | 0.343 [0.316, 0.370] | 96% | 2.59e-48 | 1.03e-47 |
| MAGIC | pooled (3 seeds, n=300) | input-free Spearman | V1 IG vs V0 IG | 0.057 [0.047, 0.067] | 72% | 3.31e-27 | 3.31e-27 |
| MAGIC | pooled (3 seeds, n=300) | input-free Spearman | V1 IG vs Direct IG | -0.062 [-0.076, -0.050] | 0% | 8.14e-48 | 2.44e-47 |
| MAGIC | pooled (3 seeds, n=300) | input-free Spearman | V0 IG vs LIME-linear (σ=0.5) | 0.286 [0.259, 0.313] | 91% | 3.51e-45 | 7.01e-45 |
| MAGIC | seed 0 (n=100) | fid+ | V1 IG vs LIME-linear (σ=0.5) | 0.296 [-0.066, 0.653] | 58% | 0.0894 | 0.268 |
| MAGIC | seed 0 (n=100) | fid+ | V1 IG vs V0 IG | -0.077 [-0.348, 0.158] | 52% | 0.794 | 1 |
| MAGIC | seed 0 (n=100) | fid+ | V1 IG vs Direct IG | -0.064 [-0.313, 0.158] | 43% | 1 | 1 |
| MAGIC | seed 0 (n=100) | fid+ | V0 IG vs LIME-linear (σ=0.5) | 0.372 [0.043, 0.697] | 56% | 0.0175 | 0.07 |
| MAGIC | seed 0 (n=100) | fid- | V1 IG vs LIME-linear (σ=0.5) | -0.403 [-0.778, -0.113] | 59% | 0.0156 | 0.0626 |
| MAGIC | seed 0 (n=100) | fid- | V1 IG vs V0 IG | -0.178 [-0.339, -0.023] | 54% | 0.0445 | 0.133 |
| MAGIC | seed 0 (n=100) | fid- | V1 IG vs Direct IG | 0.003 [-0.279, 0.239] | 39% | 0.383 | 0.383 |
| MAGIC | seed 0 (n=100) | fid- | V0 IG vs LIME-linear (σ=0.5) | -0.225 [-0.602, 0.067] | 52% | 0.17 | 0.34 |
| MAGIC | seed 0 (n=100) | infidelity | V1 IG vs LIME-linear (σ=0.5) | -37.582 [-45.156, -30.130] | 86% | 1.82e-15 | 6.35e-15 |
| MAGIC | seed 0 (n=100) | infidelity | V1 IG vs V0 IG | 0.094 [-0.441, 0.667] | 55% | 0.468 | 0.468 |
| MAGIC | seed 0 (n=100) | infidelity | V1 IG vs Direct IG | 0.900 [-0.138, 1.826] | 28% | 1.38e-06 | 2.77e-06 |
| MAGIC | seed 0 (n=100) | infidelity | V0 IG vs LIME-linear (σ=0.5) | -37.677 [-45.417, -30.211] | 86% | 1.59e-15 | 6.35e-15 |
| MAGIC | seed 0 (n=100) | input-free Spearman | V1 IG vs LIME-linear (σ=0.5) | 0.333 [0.284, 0.383] | 92% | 4.72e-16 | 1.42e-15 |
| MAGIC | seed 0 (n=100) | input-free Spearman | V1 IG vs V0 IG | 0.069 [0.049, 0.089] | 76% | 1.22e-09 | 1.22e-09 |
| MAGIC | seed 0 (n=100) | input-free Spearman | V1 IG vs Direct IG | -0.088 [-0.116, -0.065] | 0% | 7.69e-17 | 3.07e-16 |
| MAGIC | seed 0 (n=100) | input-free Spearman | V0 IG vs LIME-linear (σ=0.5) | 0.264 [0.217, 0.313] | 88% | 4.58e-15 | 9.17e-15 |
| MAGIC | seed 1 (n=100) | fid+ | V1 IG vs LIME-linear (σ=0.5) | 0.060 [-0.168, 0.273] | 56% | 0.285 | 1 |
| MAGIC | seed 1 (n=100) | fid+ | V1 IG vs V0 IG | -0.003 [-0.104, 0.100] | 39% | 0.566 | 1 |
| MAGIC | seed 1 (n=100) | fid+ | V1 IG vs Direct IG | 0.012 [-0.106, 0.114] | 39% | 0.518 | 1 |
| MAGIC | seed 1 (n=100) | fid+ | V0 IG vs LIME-linear (σ=0.5) | 0.063 [-0.176, 0.293] | 56% | 0.258 | 1 |
| MAGIC | seed 1 (n=100) | fid- | V1 IG vs LIME-linear (σ=0.5) | 0.144 [-0.052, 0.351] | 44% | 0.22 | 0.659 |
| MAGIC | seed 1 (n=100) | fid- | V1 IG vs V0 IG | 0.090 [-0.053, 0.275] | 40% | 0.157 | 0.626 |
| MAGIC | seed 1 (n=100) | fid- | V1 IG vs Direct IG | 0.044 [-0.024, 0.116] | 35% | 0.37 | 0.741 |
| MAGIC | seed 1 (n=100) | fid- | V0 IG vs LIME-linear (σ=0.5) | 0.055 [-0.124, 0.230] | 46% | 0.468 | 0.741 |
| MAGIC | seed 1 (n=100) | infidelity | V1 IG vs LIME-linear (σ=0.5) | -15.486 [-18.996, -12.162] | 82% | 8.36e-13 | 2.51e-12 |
| MAGIC | seed 1 (n=100) | infidelity | V1 IG vs V0 IG | 0.135 [-0.289, 0.657] | 47% | 0.899 | 1 |
| MAGIC | seed 1 (n=100) | infidelity | V1 IG vs Direct IG | -0.207 [-0.726, 0.170] | 55% | 0.527 | 1 |
| MAGIC | seed 1 (n=100) | infidelity | V0 IG vs LIME-linear (σ=0.5) | -15.621 [-19.086, -12.372] | 82% | 2.67e-13 | 1.07e-12 |
| MAGIC | seed 1 (n=100) | input-free Spearman | V1 IG vs LIME-linear (σ=0.5) | 0.311 [0.271, 0.352] | 96% | 1.69e-17 | 5.39e-17 |
| MAGIC | seed 1 (n=100) | input-free Spearman | V1 IG vs V0 IG | 0.052 [0.037, 0.068] | 71% | 4.77e-12 | 4.77e-12 |
| MAGIC | seed 1 (n=100) | input-free Spearman | V1 IG vs Direct IG | -0.054 [-0.078, -0.035] | 0% | 1.35e-17 | 5.39e-17 |
| MAGIC | seed 1 (n=100) | input-free Spearman | V0 IG vs LIME-linear (σ=0.5) | 0.259 [0.216, 0.302] | 90% | 1.13e-15 | 2.25e-15 |
| MAGIC | seed 2 (n=100) | fid+ | V1 IG vs LIME-linear (σ=0.5) | 0.042 [-0.229, 0.296] | 57% | 0.29 | 0.714 |
| MAGIC | seed 2 (n=100) | fid+ | V1 IG vs V0 IG | -0.058 [-0.187, 0.065] | 50% | 0.812 | 0.812 |
| MAGIC | seed 2 (n=100) | fid+ | V1 IG vs Direct IG | 0.102 [0.017, 0.196] | 43% | 0.158 | 0.632 |
| MAGIC | seed 2 (n=100) | fid+ | V0 IG vs LIME-linear (σ=0.5) | 0.100 [-0.161, 0.352] | 59% | 0.238 | 0.714 |
| MAGIC | seed 2 (n=100) | fid- | V1 IG vs LIME-linear (σ=0.5) | -0.116 [-0.333, 0.101] | 56% | 0.149 | 0.512 |
| MAGIC | seed 2 (n=100) | fid- | V1 IG vs V0 IG | -0.085 [-0.246, 0.082] | 53% | 0.235 | 0.512 |
| MAGIC | seed 2 (n=100) | fid- | V1 IG vs Direct IG | -0.090 [-0.221, 0.021] | 46% | 0.128 | 0.512 |
| MAGIC | seed 2 (n=100) | fid- | V0 IG vs LIME-linear (σ=0.5) | -0.031 [-0.245, 0.188] | 55% | 0.368 | 0.512 |
| MAGIC | seed 2 (n=100) | infidelity | V1 IG vs LIME-linear (σ=0.5) | -23.616 [-28.881, -18.501] | 83% | 3.36e-13 | 1.35e-12 |
| MAGIC | seed 2 (n=100) | infidelity | V1 IG vs V0 IG | -0.416 [-1.359, 0.614] | 57% | 0.112 | 0.112 |
| MAGIC | seed 2 (n=100) | infidelity | V1 IG vs Direct IG | 0.720 [0.208, 1.326] | 43% | 0.0158 | 0.0316 |
| MAGIC | seed 2 (n=100) | infidelity | V0 IG vs LIME-linear (σ=0.5) | -23.199 [-28.615, -18.139] | 79% | 3.1e-12 | 9.31e-12 |
| MAGIC | seed 2 (n=100) | input-free Spearman | V1 IG vs LIME-linear (σ=0.5) | 0.386 [0.338, 0.436] | 99% | 4e-18 | 1.6e-17 |
| MAGIC | seed 2 (n=100) | input-free Spearman | V1 IG vs V0 IG | 0.051 [0.033, 0.070] | 70% | 3.58e-09 | 3.58e-09 |
| MAGIC | seed 2 (n=100) | input-free Spearman | V1 IG vs Direct IG | -0.045 [-0.063, -0.031] | 0% | 7.16e-17 | 1.43e-16 |
| MAGIC | seed 2 (n=100) | input-free Spearman | V0 IG vs LIME-linear (σ=0.5) | 0.335 [0.289, 0.384] | 95% | 1.64e-17 | 4.91e-17 |
| Covertype | pooled (3 seeds, n=300) | fid+ | V1 IG vs LIME-linear (σ=0.5) | 0.034 [-0.093, 0.161] | 51% | 0.388 | 1 |
| Covertype | pooled (3 seeds, n=300) | fid+ | V1 IG vs V0 IG | 0.014 [-0.105, 0.134] | 52% | 0.778 | 1 |
| Covertype | pooled (3 seeds, n=300) | fid+ | V1 IG vs Direct IG | -0.062 [-0.158, 0.036] | 44% | 0.0906 | 0.363 |
| Covertype | pooled (3 seeds, n=300) | fid+ | V0 IG vs LIME-linear (σ=0.5) | 0.019 [-0.105, 0.144] | 52% | 0.557 | 1 |
| Covertype | pooled (3 seeds, n=300) | fid- | V1 IG vs LIME-linear (σ=0.5) | 0.008 [-0.154, 0.176] | 55% | 0.31 | 1 |
| Covertype | pooled (3 seeds, n=300) | fid- | V1 IG vs V0 IG | -0.019 [-0.160, 0.124] | 52% | 0.665 | 1 |
| Covertype | pooled (3 seeds, n=300) | fid- | V1 IG vs Direct IG | 0.034 [-0.083, 0.153] | 48% | 0.599 | 1 |
| Covertype | pooled (3 seeds, n=300) | fid- | V0 IG vs LIME-linear (σ=0.5) | 0.027 [-0.124, 0.180] | 50% | 0.689 | 1 |
| Covertype | pooled (3 seeds, n=300) | infidelity | V1 IG vs LIME-linear (σ=0.5) | 0.245 [-0.964, 1.408] | 51% | 0.951 | 0.951 |
| Covertype | pooled (3 seeds, n=300) | infidelity | V1 IG vs V0 IG | -0.894 [-1.725, -0.056] | 58% | 0.00849 | 0.0255 |
| Covertype | pooled (3 seeds, n=300) | infidelity | V1 IG vs Direct IG | 2.959 [2.155, 3.842] | 27% | 7.28e-19 | 2.91e-18 |
| Covertype | pooled (3 seeds, n=300) | infidelity | V0 IG vs LIME-linear (σ=0.5) | 1.139 [-0.108, 2.402] | 48% | 0.229 | 0.459 |
| Covertype | pooled (3 seeds, n=300) | input-free Spearman | V1 IG vs LIME-linear (σ=0.5) | 0.327 [0.288, 0.366] | 84% | 9.43e-36 | 2.83e-35 |
| Covertype | pooled (3 seeds, n=300) | input-free Spearman | V1 IG vs V0 IG | 0.084 [0.054, 0.113] | 60% | 1.49e-08 | 1.49e-08 |
| Covertype | pooled (3 seeds, n=300) | input-free Spearman | V1 IG vs Direct IG | -0.253 [-0.276, -0.230] | 0% | 8.77e-51 | 3.51e-50 |
| Covertype | pooled (3 seeds, n=300) | input-free Spearman | V0 IG vs LIME-linear (σ=0.5) | 0.243 [0.203, 0.283] | 76% | 2.47e-26 | 4.95e-26 |
| Covertype | seed 0 (n=100) | fid+ | V1 IG vs LIME-linear (σ=0.5) | -0.038 [-0.263, 0.184] | 49% | 0.869 | 1 |
| Covertype | seed 0 (n=100) | fid+ | V1 IG vs V0 IG | -0.001 [-0.221, 0.233] | 51% | 0.762 | 1 |
| Covertype | seed 0 (n=100) | fid+ | V1 IG vs Direct IG | -0.095 [-0.292, 0.105] | 44% | 0.199 | 0.796 |
| Covertype | seed 0 (n=100) | fid+ | V0 IG vs LIME-linear (σ=0.5) | -0.037 [-0.259, 0.181] | 46% | 0.937 | 1 |
| Covertype | seed 0 (n=100) | fid- | V1 IG vs LIME-linear (σ=0.5) | -0.105 [-0.393, 0.177] | 55% | 0.396 | 1 |
| Covertype | seed 0 (n=100) | fid- | V1 IG vs V0 IG | -0.057 [-0.308, 0.189] | 47% | 0.794 | 1 |
| Covertype | seed 0 (n=100) | fid- | V1 IG vs Direct IG | 0.071 [-0.144, 0.301] | 49% | 0.793 | 1 |
| Covertype | seed 0 (n=100) | fid- | V0 IG vs LIME-linear (σ=0.5) | -0.048 [-0.338, 0.236] | 48% | 0.904 | 1 |
| Covertype | seed 0 (n=100) | infidelity | V1 IG vs LIME-linear (σ=0.5) | 0.606 [-1.300, 2.594] | 52% | 0.967 | 1 |
| Covertype | seed 0 (n=100) | infidelity | V1 IG vs V0 IG | -0.599 [-2.225, 0.947] | 54% | 0.592 | 1 |
| Covertype | seed 0 (n=100) | infidelity | V1 IG vs Direct IG | 3.749 [2.296, 5.410] | 19% | 1.57e-10 | 6.27e-10 |
| Covertype | seed 0 (n=100) | infidelity | V0 IG vs LIME-linear (σ=0.5) | 1.205 [-1.077, 3.605] | 52% | 0.85 | 1 |
| Covertype | seed 0 (n=100) | input-free Spearman | V1 IG vs LIME-linear (σ=0.5) | 0.327 [0.256, 0.399] | 84% | 1.4e-12 | 4.21e-12 |
| Covertype | seed 0 (n=100) | input-free Spearman | V1 IG vs V0 IG | 0.063 [0.012, 0.116] | 57% | 0.0208 | 0.0208 |
| Covertype | seed 0 (n=100) | input-free Spearman | V1 IG vs Direct IG | -0.255 [-0.298, -0.216] | 0% | 3.88e-18 | 1.55e-17 |
| Covertype | seed 0 (n=100) | input-free Spearman | V0 IG vs LIME-linear (σ=0.5) | 0.264 [0.200, 0.330] | 77% | 3.87e-11 | 7.74e-11 |
| Covertype | seed 1 (n=100) | fid+ | V1 IG vs LIME-linear (σ=0.5) | 0.104 [-0.128, 0.336] | 56% | 0.334 | 1 |
| Covertype | seed 1 (n=100) | fid+ | V1 IG vs V0 IG | 0.027 [-0.210, 0.258] | 52% | 0.744 | 1 |
| Covertype | seed 1 (n=100) | fid+ | V1 IG vs Direct IG | -0.036 [-0.209, 0.135] | 48% | 0.516 | 1 |
| Covertype | seed 1 (n=100) | fid+ | V0 IG vs LIME-linear (σ=0.5) | 0.077 [-0.168, 0.321] | 54% | 0.589 | 1 |
| Covertype | seed 1 (n=100) | fid- | V1 IG vs LIME-linear (σ=0.5) | 0.145 [-0.190, 0.494] | 55% | 0.749 | 1 |
| Covertype | seed 1 (n=100) | fid- | V1 IG vs V0 IG | -0.011 [-0.294, 0.280] | 53% | 0.596 | 1 |
| Covertype | seed 1 (n=100) | fid- | V1 IG vs Direct IG | -0.029 [-0.264, 0.188] | 48% | 0.767 | 1 |
| Covertype | seed 1 (n=100) | fid- | V0 IG vs LIME-linear (σ=0.5) | 0.155 [-0.163, 0.486] | 47% | 0.992 | 1 |
| Covertype | seed 1 (n=100) | infidelity | V1 IG vs LIME-linear (σ=0.5) | 0.193 [-2.404, 2.596] | 46% | 0.411 | 0.411 |
| Covertype | seed 1 (n=100) | infidelity | V1 IG vs V0 IG | -0.697 [-2.272, 0.922] | 58% | 0.126 | 0.262 |
| Covertype | seed 1 (n=100) | infidelity | V1 IG vs Direct IG | 3.515 [2.078, 5.152] | 26% | 9.85e-08 | 3.94e-07 |
| Covertype | seed 1 (n=100) | infidelity | V0 IG vs LIME-linear (σ=0.5) | 0.889 [-1.451, 3.080] | 41% | 0.0875 | 0.262 |
| Covertype | seed 1 (n=100) | input-free Spearman | V1 IG vs LIME-linear (σ=0.5) | 0.302 [0.240, 0.365] | 81% | 1.51e-12 | 4.54e-12 |
| Covertype | seed 1 (n=100) | input-free Spearman | V1 IG vs V0 IG | 0.129 [0.075, 0.186] | 64% | 4.17e-05 | 4.17e-05 |
| Covertype | seed 1 (n=100) | input-free Spearman | V1 IG vs Direct IG | -0.300 [-0.343, -0.260] | 0% | 3.86e-18 | 1.55e-17 |
| Covertype | seed 1 (n=100) | input-free Spearman | V0 IG vs LIME-linear (σ=0.5) | 0.173 [0.092, 0.252] | 69% | 1.14e-05 | 2.28e-05 |
| Covertype | seed 2 (n=100) | fid+ | V1 IG vs LIME-linear (σ=0.5) | 0.036 [-0.168, 0.229] | 49% | 0.485 | 1 |
| Covertype | seed 2 (n=100) | fid+ | V1 IG vs V0 IG | 0.017 [-0.132, 0.157] | 53% | 0.572 | 1 |
| Covertype | seed 2 (n=100) | fid+ | V1 IG vs Direct IG | -0.055 [-0.180, 0.059] | 41% | 0.232 | 0.928 |
| Covertype | seed 2 (n=100) | fid+ | V0 IG vs LIME-linear (σ=0.5) | 0.018 [-0.170, 0.187] | 55% | 0.462 | 1 |
| Covertype | seed 2 (n=100) | fid- | V1 IG vs LIME-linear (σ=0.5) | -0.014 [-0.236, 0.225] | 55% | 0.503 | 1 |
| Covertype | seed 2 (n=100) | fid- | V1 IG vs V0 IG | 0.011 [-0.186, 0.210] | 57% | 0.53 | 1 |
| Covertype | seed 2 (n=100) | fid- | V1 IG vs Direct IG | 0.060 [-0.092, 0.218] | 47% | 0.709 | 1 |
| Covertype | seed 2 (n=100) | fid- | V0 IG vs LIME-linear (σ=0.5) | -0.025 [-0.192, 0.147] | 54% | 0.538 | 1 |
| Covertype | seed 2 (n=100) | infidelity | V1 IG vs LIME-linear (σ=0.5) | -0.063 [-1.665, 1.611] | 55% | 0.334 | 0.668 |
| Covertype | seed 2 (n=100) | infidelity | V1 IG vs V0 IG | -1.386 [-2.495, -0.417] | 63% | 0.0071 | 0.0213 |
| Covertype | seed 2 (n=100) | infidelity | V1 IG vs Direct IG | 1.613 [0.575, 2.982] | 37% | 0.00135 | 0.00541 |
| Covertype | seed 2 (n=100) | infidelity | V0 IG vs LIME-linear (σ=0.5) | 1.323 [-0.519, 3.261] | 52% | 0.845 | 0.845 |
| Covertype | seed 2 (n=100) | input-free Spearman | V1 IG vs LIME-linear (σ=0.5) | 0.353 [0.281, 0.424] | 86% | 1.62e-13 | 4.22e-13 |
| Covertype | seed 2 (n=100) | input-free Spearman | V1 IG vs V0 IG | 0.060 [0.019, 0.101] | 60% | 0.000502 | 0.000502 |
| Covertype | seed 2 (n=100) | input-free Spearman | V1 IG vs Direct IG | -0.203 [-0.241, -0.169] | 0% | 5.65e-18 | 2.26e-17 |
| Covertype | seed 2 (n=100) | input-free Spearman | V0 IG vs LIME-linear (σ=0.5) | 0.293 [0.236, 0.353] | 83% | 1.41e-13 | 4.22e-13 |
