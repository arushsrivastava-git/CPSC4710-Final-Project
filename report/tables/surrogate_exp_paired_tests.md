Paired tests on identical test points (seed-0 ResNet). Positive diff means A > B (better for fid+, worse for fid-/infidelity).

| dataset | metric | comparison (A - B) | mean diff [95% CI] | A better rate | p (Wilcoxon) | p (Holm) |
|---|---|---|---|---|---|---|
| Breast Cancer | fid+ | V1 IG vs V0 IG | 0.022 [-0.005, 0.049] | 62% | 0.0258 | 0.155 |
| Breast Cancer | fid+ | V1 SG×in vs V0 SG×in | -0.009 [-0.017, -0.002] | 30% | 0.0131 | 0.105 |
| Breast Cancer | fid+ | V1 SG vs V0 SG | -0.012 [-0.019, -0.005] | 29% | 0.00168 | 0.0201 |
| Breast Cancer | fid+ | V1 Grad×in vs V0 Grad×in | -0.003 [-0.012, 0.006] | 40% | 0.428 | 1 |
| Breast Cancer | fid+ | V1 IG vs LIME-linear (σ=0.5) | 0.082 [0.024, 0.139] | 62% | 0.00203 | 0.0224 |
| Breast Cancer | fid+ | V0 IG vs LIME-linear (σ=0.5) | 0.060 [0.011, 0.111] | 59% | 0.011 | 0.099 |
| Breast Cancer | fid+ | V1 SG×in vs LIME-linear (σ=0.5) | -0.044 [-0.066, -0.022] | 31% | 0.000316 | 0.00411 |
| Breast Cancer | fid+ | V1 IG vs Direct IG | -0.045 [-0.090, -0.000] | 34% | 0.0141 | 0.105 |
| Breast Cancer | fid+ | V0 IG vs Direct IG | -0.067 [-0.112, -0.022] | 35% | 0.00282 | 0.0282 |
| Breast Cancer | fid+ | V1 SG×in vs Direct SG×in | 0.000 [-0.001, 0.001] | 10% | 0.629 | 1 |
| Breast Cancer | fid+ | V1 SG vs Direct SG | -0.000 [-0.003, 0.002] | 16% | 1 | 1 |
| Breast Cancer | fid+ | V2 IG vs V1 IG | -0.007 [-0.019, 0.005] | 34% | 0.0514 | 0.257 |
| Breast Cancer | fid+ | V3 IG vs V1 IG | 0.002 [-0.003, 0.006] | 27% | 0.942 | 1 |
| Breast Cancer | fid- | V1 IG vs V0 IG | -0.005 [-0.020, 0.009] | 52% | 0.422 | 1 |
| Breast Cancer | fid- | V1 SG×in vs V0 SG×in | 0.005 [0.002, 0.008] | 22% | 0.000184 | 0.0024 |
| Breast Cancer | fid- | V1 SG vs V0 SG | 0.010 [0.003, 0.018] | 26% | 0.000935 | 0.0103 |
| Breast Cancer | fid- | V1 Grad×in vs V0 Grad×in | 0.003 [-0.002, 0.007] | 33% | 0.0522 | 0.418 |
| Breast Cancer | fid- | V1 IG vs LIME-linear (σ=0.5) | -0.042 [-0.072, -0.012] | 69% | 0.00133 | 0.0119 |
| Breast Cancer | fid- | V0 IG vs LIME-linear (σ=0.5) | -0.037 [-0.061, -0.013] | 70% | 0.000936 | 0.0103 |
| Breast Cancer | fid- | V1 SG×in vs LIME-linear (σ=0.5) | 0.016 [0.007, 0.025] | 36% | 0.000523 | 0.00628 |
| Breast Cancer | fid- | V1 IG vs Direct IG | 0.020 [-0.003, 0.046] | 44% | 0.581 | 1 |
| Breast Cancer | fid- | V0 IG vs Direct IG | 0.025 [-0.005, 0.057] | 49% | 0.568 | 1 |
| Breast Cancer | fid- | V1 SG×in vs Direct SG×in | 0.000 [-0.000, 0.000] | 10% | 0.658 | 1 |
| Breast Cancer | fid- | V1 SG vs Direct SG | 0.000 [-0.001, 0.001] | 12% | 0.67 | 1 |
| Breast Cancer | fid- | V2 IG vs V1 IG | -0.001 [-0.007, 0.005] | 43% | 0.68 | 1 |
| Breast Cancer | fid- | V3 IG vs V1 IG | -0.005 [-0.014, 0.002] | 24% | 0.623 | 1 |
| Breast Cancer | infidelity | V1 IG vs V0 IG | 0.189 [0.123, 0.261] | 26% | 5.69e-07 | 3.98e-06 |
| Breast Cancer | infidelity | V1 SG×in vs V0 SG×in | 0.009 [0.006, 0.011] | 15% | 6.21e-11 | 6.21e-10 |
| Breast Cancer | infidelity | V1 SG vs V0 SG | -0.042 [-0.065, -0.019] | 56% | 0.000753 | 0.00301 |
| Breast Cancer | infidelity | V1 Grad×in vs V0 Grad×in | 0.013 [0.009, 0.017] | 17% | 4.11e-09 | 3.7e-08 |
| Breast Cancer | infidelity | V1 IG vs LIME-linear (σ=0.5) | -0.008 [-0.125, 0.108] | 62% | 0.365 | 0.365 |
| Breast Cancer | infidelity | V0 IG vs LIME-linear (σ=0.5) | -0.197 [-0.277, -0.127] | 77% | 2.82e-07 | 2.26e-06 |
| Breast Cancer | infidelity | V1 SG×in vs LIME-linear (σ=0.5) | 0.148 [0.117, 0.178] | 14% | 3.39e-12 | 4.4e-11 |
| Breast Cancer | infidelity | V1 IG vs Direct IG | -0.581 [-0.786, -0.393] | 87% | 1.57e-11 | 1.89e-10 |
| Breast Cancer | infidelity | V0 IG vs Direct IG | -0.771 [-0.990, -0.567] | 83% | 4.65e-11 | 5.12e-10 |
| Breast Cancer | infidelity | V1 SG×in vs Direct SG×in | -0.001 [-0.001, -0.000] | 71% | 2.93e-05 | 0.000176 |
| Breast Cancer | infidelity | V1 SG vs Direct SG | 0.007 [0.003, 0.011] | 30% | 0.000246 | 0.00123 |
| Breast Cancer | infidelity | V2 IG vs V1 IG | -0.079 [-0.113, -0.047] | 63% | 0.000907 | 0.00301 |
| Breast Cancer | infidelity | V3 IG vs V1 IG | -0.007 [-0.011, -0.002] | 62% | 0.00252 | 0.00504 |
| Breast Cancer | infidelity (opt scaled) | V1 IG vs V0 IG | -0.003 [-0.011, 0.004] | 48% | 0.656 | 1 |
| Breast Cancer | infidelity (opt scaled) | V1 SG×in vs V0 SG×in | 0.002 [0.001, 0.003] | 34% | 1.25e-05 | 0.0001 |
| Breast Cancer | infidelity (opt scaled) | V1 SG vs V0 SG | 0.002 [0.001, 0.004] | 34% | 2.04e-05 | 0.000143 |
| Breast Cancer | infidelity (opt scaled) | V1 Grad×in vs V0 Grad×in | 0.003 [0.002, 0.005] | 27% | 4.29e-06 | 4.63e-05 |
| Breast Cancer | infidelity (opt scaled) | V1 IG vs LIME-linear (σ=0.5) | -0.031 [-0.048, -0.015] | 72% | 4.21e-06 | 4.63e-05 |
| Breast Cancer | infidelity (opt scaled) | V0 IG vs LIME-linear (σ=0.5) | -0.028 [-0.043, -0.015] | 78% | 2.19e-07 | 2.63e-06 |
| Breast Cancer | infidelity (opt scaled) | V1 SG×in vs LIME-linear (σ=0.5) | 0.021 [0.015, 0.028] | 8% | 5.83e-14 | 7.58e-13 |
| Breast Cancer | infidelity (opt scaled) | V1 IG vs Direct IG | -0.009 [-0.015, -0.003] | 74% | 4.57e-06 | 4.63e-05 |
| Breast Cancer | infidelity (opt scaled) | V0 IG vs Direct IG | -0.006 [-0.017, 0.006] | 64% | 0.00445 | 0.0223 |
| Breast Cancer | infidelity (opt scaled) | V1 SG×in vs Direct SG×in | 0.000 [0.000, 0.000] | 35% | 0.00774 | 0.031 |
| Breast Cancer | infidelity (opt scaled) | V1 SG vs Direct SG | 0.000 [0.000, 0.000] | 31% | 0.000191 | 0.00114 |
| Breast Cancer | infidelity (opt scaled) | V2 IG vs V1 IG | -0.000 [-0.002, 0.001] | 47% | 0.607 | 1 |
| Breast Cancer | infidelity (opt scaled) | V3 IG vs V1 IG | -0.001 [-0.004, 0.000] | 51% | 0.313 | 0.938 |
| Spambase | fid+ | V1 IG vs V0 IG | 0.009 [-0.028, 0.045] | 51% | 0.901 | 1 |
| Spambase | fid+ | V1 SG×in vs V0 SG×in | -0.001 [-0.007, 0.007] | 46% | 0.141 | 0.988 |
| Spambase | fid+ | V1 SG vs V0 SG | -0.014 [-0.022, -0.006] | 38% | 0.000842 | 0.0109 |
| Spambase | fid+ | V1 Grad×in vs V0 Grad×in | -0.001 [-0.009, 0.011] | 48% | 0.32 | 1 |
| Spambase | fid+ | V1 IG vs LIME-linear (σ=0.5) | 0.071 [0.017, 0.124] | 62% | 0.00582 | 0.0699 |
| Spambase | fid+ | V0 IG vs LIME-linear (σ=0.5) | 0.062 [0.012, 0.113] | 61% | 0.00836 | 0.092 |
| Spambase | fid+ | V1 SG×in vs LIME-linear (σ=0.5) | -0.018 [-0.041, 0.005] | 39% | 0.0235 | 0.211 |
| Spambase | fid+ | V1 IG vs Direct IG | 0.002 [-0.018, 0.023] | 45% | 0.421 | 1 |
| Spambase | fid+ | V0 IG vs Direct IG | -0.007 [-0.047, 0.031] | 49% | 0.929 | 1 |
| Spambase | fid+ | V1 SG×in vs Direct SG×in | -0.000 [-0.003, 0.002] | 38% | 0.747 | 1 |
| Spambase | fid+ | V1 SG vs Direct SG | 0.000 [-0.001, 0.002] | 36% | 0.986 | 1 |
| Spambase | fid+ | V2 IG vs V1 IG | -0.014 [-0.026, -0.003] | 39% | 0.0332 | 0.266 |
| Spambase | fid+ | V3 IG vs V1 IG | 0.001 [-0.004, 0.007] | 62% | 0.00954 | 0.0954 |
| Spambase | fid- | V1 IG vs V0 IG | -0.006 [-0.015, 0.002] | 52% | 0.37 | 1 |
| Spambase | fid- | V1 SG×in vs V0 SG×in | 0.002 [-0.000, 0.004] | 47% | 0.0927 | 0.649 |
| Spambase | fid- | V1 SG vs V0 SG | 0.009 [0.005, 0.014] | 32% | 0.000128 | 0.00166 |
| Spambase | fid- | V1 Grad×in vs V0 Grad×in | 0.003 [0.001, 0.005] | 36% | 0.00182 | 0.02 |
| Spambase | fid- | V1 IG vs LIME-linear (σ=0.5) | -0.018 [-0.032, -0.005] | 61% | 0.0111 | 0.111 |
| Spambase | fid- | V0 IG vs LIME-linear (σ=0.5) | -0.012 [-0.025, 0.001] | 61% | 0.0222 | 0.2 |
| Spambase | fid- | V1 SG×in vs LIME-linear (σ=0.5) | 0.014 [0.006, 0.023] | 38% | 0.000734 | 0.00881 |
| Spambase | fid- | V1 IG vs Direct IG | 0.009 [0.002, 0.017] | 47% | 0.11 | 0.659 |
| Spambase | fid- | V0 IG vs Direct IG | 0.016 [0.005, 0.027] | 46% | 0.0391 | 0.313 |
| Spambase | fid- | V1 SG×in vs Direct SG×in | -0.001 [-0.002, 0.000] | 42% | 0.112 | 0.659 |
| Spambase | fid- | V1 SG vs Direct SG | 0.000 [-0.001, 0.002] | 41% | 0.381 | 1 |
| Spambase | fid- | V2 IG vs V1 IG | 0.001 [-0.005, 0.007] | 45% | 0.234 | 0.936 |
| Spambase | fid- | V3 IG vs V1 IG | -0.000 [-0.002, 0.002] | 52% | 0.439 | 1 |
| Spambase | infidelity | V1 IG vs V0 IG | 0.093 [0.028, 0.166] | 46% | 0.048 | 0.144 |
| Spambase | infidelity | V1 SG×in vs V0 SG×in | 0.018 [0.013, 0.023] | 21% | 8.58e-12 | 9.44e-11 |
| Spambase | infidelity | V1 SG vs V0 SG | 0.045 [0.031, 0.060] | 26% | 3.27e-10 | 2.62e-09 |
| Spambase | infidelity | V1 Grad×in vs V0 Grad×in | 0.025 [0.018, 0.032] | 23% | 8.79e-12 | 9.44e-11 |
| Spambase | infidelity | V1 IG vs LIME-linear (σ=0.5) | -0.271 [-0.375, -0.169] | 84% | 8.5e-11 | 7.65e-10 |
| Spambase | infidelity | V0 IG vs LIME-linear (σ=0.5) | -0.363 [-0.456, -0.281] | 92% | 2.54e-16 | 3.3e-15 |
| Spambase | infidelity | V1 SG×in vs LIME-linear (σ=0.5) | 0.107 [0.077, 0.139] | 27% | 1.81e-09 | 1.27e-08 |
| Spambase | infidelity | V1 IG vs Direct IG | -0.100 [-0.184, -0.014] | 59% | 0.00383 | 0.0192 |
| Spambase | infidelity | V0 IG vs Direct IG | -0.193 [-0.295, -0.090] | 65% | 3.86e-05 | 0.000232 |
| Spambase | infidelity | V1 SG×in vs Direct SG×in | -0.004 [-0.004, -0.003] | 87% | 1.98e-15 | 2.38e-14 |
| Spambase | infidelity | V1 SG vs Direct SG | -0.002 [-0.004, 0.000] | 55% | 0.0533 | 0.144 |
| Spambase | infidelity | V2 IG vs V1 IG | -0.071 [-0.137, -0.021] | 60% | 0.00943 | 0.0377 |
| Spambase | infidelity | V3 IG vs V1 IG | 0.003 [-0.002, 0.008] | 46% | 0.151 | 0.151 |
| Spambase | infidelity (opt scaled) | V1 IG vs V0 IG | -0.004 [-0.010, 0.002] | 57% | 0.0233 | 0.14 |
| Spambase | infidelity (opt scaled) | V1 SG×in vs V0 SG×in | 0.006 [0.004, 0.008] | 15% | 1.79e-11 | 1.79e-10 |
| Spambase | infidelity (opt scaled) | V1 SG vs V0 SG | -0.012 [-0.019, -0.005] | 57% | 0.0152 | 0.106 |
| Spambase | infidelity (opt scaled) | V1 Grad×in vs V0 Grad×in | 0.008 [0.005, 0.011] | 20% | 8.21e-10 | 7.39e-09 |
| Spambase | infidelity (opt scaled) | V1 IG vs LIME-linear (σ=0.5) | -0.059 [-0.081, -0.040] | 89% | 3.51e-14 | 4.21e-13 |
| Spambase | infidelity (opt scaled) | V0 IG vs LIME-linear (σ=0.5) | -0.055 [-0.075, -0.038] | 89% | 1.38e-14 | 1.79e-13 |
| Spambase | infidelity (opt scaled) | V1 SG×in vs LIME-linear (σ=0.5) | 0.029 [0.020, 0.039] | 15% | 4.22e-14 | 4.64e-13 |
| Spambase | infidelity (opt scaled) | V1 IG vs Direct IG | 0.001 [-0.006, 0.009] | 50% | 0.76 | 1 |
| Spambase | infidelity (opt scaled) | V0 IG vs Direct IG | 0.005 [-0.007, 0.017] | 48% | 0.274 | 1 |
| Spambase | infidelity (opt scaled) | V1 SG×in vs Direct SG×in | -0.000 [-0.001, -0.000] | 70% | 5.13e-06 | 4.11e-05 |
| Spambase | infidelity (opt scaled) | V1 SG vs Direct SG | 0.001 [-0.000, 0.002] | 55% | 0.986 | 1 |
| Spambase | infidelity (opt scaled) | V2 IG vs V1 IG | 0.000 [-0.002, 0.002] | 52% | 0.628 | 1 |
| Spambase | infidelity (opt scaled) | V3 IG vs V1 IG | 0.001 [-0.001, 0.002] | 43% | 0.0357 | 0.178 |
| MAGIC | fid+ | V1 IG vs V0 IG | -0.077 [-0.339, 0.160] | 52% | 0.794 | 1 |
| MAGIC | fid+ | V1 SG×in vs V0 SG×in | 0.027 [-0.036, 0.084] | 29% | 0.0904 | 0.894 |
| MAGIC | fid+ | V1 SG vs V0 SG | 0.007 [-0.036, 0.050] | 24% | 0.918 | 1 |
| MAGIC | fid+ | V1 Grad×in vs V0 Grad×in | -0.018 [-0.145, 0.102] | 39% | 0.849 | 1 |
| MAGIC | fid+ | V1 IG vs LIME-linear (σ=0.5) | 0.296 [-0.069, 0.664] | 58% | 0.0894 | 0.894 |
| MAGIC | fid+ | V0 IG vs LIME-linear (σ=0.5) | 0.372 [0.044, 0.693] | 56% | 0.0175 | 0.228 |
| MAGIC | fid+ | V1 SG×in vs LIME-linear (σ=0.5) | 0.199 [-0.008, 0.423] | 52% | 0.112 | 0.897 |
| MAGIC | fid+ | V1 IG vs Direct IG | -0.064 [-0.309, 0.158] | 43% | 1 | 1 |
| MAGIC | fid+ | V0 IG vs Direct IG | 0.012 [-0.219, 0.234] | 48% | 0.956 | 1 |
| MAGIC | fid+ | V1 SG×in vs Direct SG×in | 0.017 [0.001, 0.037] | 10% | 0.064 | 0.704 |
| MAGIC | fid+ | V1 SG vs Direct SG | -0.016 [-0.034, -0.000] | 5% | 0.0358 | 0.43 |
| MAGIC | fid+ | V2 IG vs V1 IG | -0.075 [-0.224, 0.078] | 34% | 0.233 | 1 |
| MAGIC | fid+ | V3 IG vs V1 IG | -0.034 [-0.117, 0.037] | 32% | 0.449 | 1 |
| MAGIC | fid- | V1 IG vs V0 IG | -0.178 [-0.343, -0.019] | 54% | 0.0445 | 0.489 |
| MAGIC | fid- | V1 SG×in vs V0 SG×in | -0.112 [-0.245, -0.010] | 24% | 0.525 | 1 |
| MAGIC | fid- | V1 SG vs V0 SG | -0.062 [-0.144, -0.008] | 28% | 0.0727 | 0.727 |
| MAGIC | fid- | V1 Grad×in vs V0 Grad×in | 0.036 [-0.085, 0.168] | 40% | 0.737 | 1 |
| MAGIC | fid- | V1 IG vs LIME-linear (σ=0.5) | -0.403 [-0.777, -0.113] | 59% | 0.0156 | 0.188 |
| MAGIC | fid- | V0 IG vs LIME-linear (σ=0.5) | -0.225 [-0.621, 0.074] | 52% | 0.17 | 1 |
| MAGIC | fid- | V1 SG×in vs LIME-linear (σ=0.5) | -0.161 [-0.434, 0.071] | 46% | 0.915 | 1 |
| MAGIC | fid- | V1 IG vs Direct IG | 0.003 [-0.269, 0.240] | 39% | 0.383 | 1 |
| MAGIC | fid- | V0 IG vs Direct IG | 0.182 [-0.112, 0.432] | 38% | 0.00933 | 0.121 |
| MAGIC | fid- | V1 SG×in vs Direct SG×in | -0.002 [-0.014, 0.008] | 8% | 0.925 | 1 |
| MAGIC | fid- | V1 SG vs Direct SG | 0.010 [-0.015, 0.042] | 13% | 0.879 | 1 |
| MAGIC | fid- | V2 IG vs V1 IG | 0.019 [-0.122, 0.166] | 44% | 0.587 | 1 |
| MAGIC | fid- | V3 IG vs V1 IG | -0.001 [-0.097, 0.096] | 35% | 0.585 | 1 |
| MAGIC | infidelity | V1 IG vs V0 IG | 0.094 [-0.450, 0.665] | 55% | 0.468 | 1 |
| MAGIC | infidelity | V1 SG×in vs V0 SG×in | 0.099 [-0.152, 0.371] | 50% | 0.762 | 1 |
| MAGIC | infidelity | V1 SG vs V0 SG | -0.058 [-0.376, 0.262] | 57% | 0.294 | 1 |
| MAGIC | infidelity | V1 Grad×in vs V0 Grad×in | -0.958 [-3.389, 1.168] | 41% | 0.15 | 1 |
| MAGIC | infidelity | V1 IG vs LIME-linear (σ=0.5) | -37.582 [-45.138, -30.317] | 86% | 1.82e-15 | 2.19e-14 |
| MAGIC | infidelity | V0 IG vs LIME-linear (σ=0.5) | -37.677 [-45.449, -30.333] | 86% | 1.59e-15 | 2.06e-14 |
| MAGIC | infidelity | V1 SG×in vs LIME-linear (σ=0.5) | -4.702 [-7.471, -1.950] | 65% | 0.000261 | 0.00235 |
| MAGIC | infidelity | V1 IG vs Direct IG | 0.900 [-0.124, 1.823] | 28% | 1.38e-06 | 1.52e-05 |
| MAGIC | infidelity | V0 IG vs Direct IG | 0.806 [-0.438, 1.794] | 30% | 2.99e-05 | 0.000299 |
| MAGIC | infidelity | V1 SG×in vs Direct SG×in | -0.032 [-0.107, 0.053] | 55% | 0.0881 | 0.705 |
| MAGIC | infidelity | V1 SG vs Direct SG | -0.040 [-0.156, 0.096] | 53% | 0.201 | 1 |
| MAGIC | infidelity | V2 IG vs V1 IG | -0.282 [-1.290, 0.537] | 51% | 0.494 | 1 |
| MAGIC | infidelity | V3 IG vs V1 IG | -0.199 [-0.740, 0.200] | 45% | 0.789 | 1 |
| MAGIC | infidelity (opt scaled) | V1 IG vs V0 IG | -0.008 [-0.386, 0.352] | 55% | 0.767 | 1 |
| MAGIC | infidelity (opt scaled) | V1 SG×in vs V0 SG×in | -0.016 [-0.069, 0.032] | 50% | 0.926 | 1 |
| MAGIC | infidelity (opt scaled) | V1 SG vs V0 SG | -0.042 [-0.092, 0.000] | 59% | 0.18 | 1 |
| MAGIC | infidelity (opt scaled) | V1 Grad×in vs V0 Grad×in | 0.512 [0.119, 0.940] | 35% | 0.00392 | 0.0392 |
| MAGIC | infidelity (opt scaled) | V1 IG vs LIME-linear (σ=0.5) | -5.599 [-7.372, -3.901] | 85% | 1.27e-13 | 1.65e-12 |
| MAGIC | infidelity (opt scaled) | V0 IG vs LIME-linear (σ=0.5) | -5.591 [-7.440, -3.726] | 85% | 1.6e-13 | 1.92e-12 |
| MAGIC | infidelity (opt scaled) | V1 SG×in vs LIME-linear (σ=0.5) | -0.243 [-1.165, 0.656] | 46% | 0.781 | 1 |
| MAGIC | infidelity (opt scaled) | V1 IG vs Direct IG | 0.281 [-0.258, 0.943] | 35% | 0.003 | 0.033 |
| MAGIC | infidelity (opt scaled) | V0 IG vs Direct IG | 0.289 [-0.443, 1.234] | 39% | 0.0381 | 0.343 |
| MAGIC | infidelity (opt scaled) | V1 SG×in vs Direct SG×in | 0.001 [-0.013, 0.017] | 46% | 0.874 | 1 |
| MAGIC | infidelity (opt scaled) | V1 SG vs Direct SG | -0.002 [-0.016, 0.011] | 40% | 0.115 | 0.923 |
| MAGIC | infidelity (opt scaled) | V2 IG vs V1 IG | 0.137 [-0.061, 0.360] | 47% | 0.417 | 1 |
| MAGIC | infidelity (opt scaled) | V3 IG vs V1 IG | 0.069 [-0.174, 0.448] | 51% | 0.177 | 1 |
| Covertype | fid+ | V1 IG vs V0 IG | -0.001 [-0.226, 0.237] | 51% | 0.762 | 1 |
| Covertype | fid+ | V1 SG×in vs V0 SG×in | 0.041 [-0.017, 0.093] | 42% | 0.0104 | 0.135 |
| Covertype | fid+ | V1 SG vs V0 SG | 0.015 [-0.062, 0.090] | 33% | 0.901 | 1 |
| Covertype | fid+ | V1 Grad×in vs V0 Grad×in | 0.049 [-0.062, 0.157] | 48% | 0.567 | 1 |
| Covertype | fid+ | V1 IG vs LIME-linear (σ=0.5) | -0.038 [-0.270, 0.188] | 49% | 0.869 | 1 |
| Covertype | fid+ | V0 IG vs LIME-linear (σ=0.5) | -0.037 [-0.260, 0.181] | 46% | 0.937 | 1 |
| Covertype | fid+ | V1 SG×in vs LIME-linear (σ=0.5) | -0.208 [-0.419, -0.009] | 42% | 0.114 | 1 |
| Covertype | fid+ | V1 IG vs Direct IG | -0.095 [-0.289, 0.111] | 44% | 0.199 | 1 |
| Covertype | fid+ | V0 IG vs Direct IG | -0.094 [-0.292, 0.101] | 45% | 0.301 | 1 |
| Covertype | fid+ | V1 SG×in vs Direct SG×in | 0.001 [-0.025, 0.029] | 11% | 0.538 | 1 |
| Covertype | fid+ | V1 SG vs Direct SG | -0.017 [-0.054, 0.017] | 10% | 0.179 | 1 |
| Covertype | fid+ | V2 IG vs V1 IG | 0.105 [-0.050, 0.263] | 53% | 0.441 | 1 |
| Covertype | fid+ | V3 IG vs V1 IG | 0.081 [-0.070, 0.231] | 57% | 0.196 | 1 |
| Covertype | fid- | V1 IG vs V0 IG | -0.057 [-0.306, 0.186] | 47% | 0.794 | 1 |
| Covertype | fid- | V1 SG×in vs V0 SG×in | -0.018 [-0.075, 0.040] | 35% | 0.472 | 1 |
| Covertype | fid- | V1 SG vs V0 SG | 0.043 [-0.001, 0.087] | 27% | 0.0966 | 1 |
| Covertype | fid- | V1 Grad×in vs V0 Grad×in | 0.009 [-0.150, 0.166] | 45% | 0.977 | 1 |
| Covertype | fid- | V1 IG vs LIME-linear (σ=0.5) | -0.105 [-0.399, 0.184] | 55% | 0.396 | 1 |
| Covertype | fid- | V0 IG vs LIME-linear (σ=0.5) | -0.048 [-0.335, 0.229] | 48% | 0.904 | 1 |
| Covertype | fid- | V1 SG×in vs LIME-linear (σ=0.5) | 0.094 [-0.121, 0.315] | 47% | 0.408 | 1 |
| Covertype | fid- | V1 IG vs Direct IG | 0.071 [-0.149, 0.297] | 49% | 0.793 | 1 |
| Covertype | fid- | V0 IG vs Direct IG | 0.128 [-0.076, 0.332] | 48% | 0.277 | 1 |
| Covertype | fid- | V1 SG×in vs Direct SG×in | 0.022 [-0.018, 0.064] | 11% | 0.265 | 1 |
| Covertype | fid- | V1 SG vs Direct SG | 0.024 [-0.012, 0.060] | 11% | 0.0529 | 0.688 |
| Covertype | fid- | V2 IG vs V1 IG | 0.011 [-0.156, 0.174] | 48% | 0.795 | 1 |
| Covertype | fid- | V3 IG vs V1 IG | 0.082 [-0.087, 0.248] | 45% | 0.507 | 1 |
| Covertype | infidelity | V1 IG vs V0 IG | -0.599 [-2.258, 0.940] | 54% | 0.592 | 1 |
| Covertype | infidelity | V1 SG×in vs V0 SG×in | -0.067 [-0.237, 0.091] | 48% | 0.912 | 1 |
| Covertype | infidelity | V1 SG vs V0 SG | 0.008 [-0.150, 0.166] | 49% | 0.767 | 1 |
| Covertype | infidelity | V1 Grad×in vs V0 Grad×in | -1.726 [-3.252, -0.380] | 55% | 0.174 | 1 |
| Covertype | infidelity | V1 IG vs LIME-linear (σ=0.5) | 0.606 [-1.255, 2.579] | 52% | 0.967 | 1 |
| Covertype | infidelity | V0 IG vs LIME-linear (σ=0.5) | 1.205 [-1.068, 3.628] | 52% | 0.85 | 1 |
| Covertype | infidelity | V1 SG×in vs LIME-linear (σ=0.5) | 5.848 [3.740, 8.186] | 21% | 3.34e-09 | 3.67e-08 |
| Covertype | infidelity | V1 IG vs Direct IG | 3.749 [2.292, 5.390] | 19% | 1.57e-10 | 2.04e-09 |
| Covertype | infidelity | V0 IG vs Direct IG | 4.348 [2.539, 6.272] | 21% | 2.77e-09 | 3.32e-08 |
| Covertype | infidelity | V1 SG×in vs Direct SG×in | -0.021 [-0.097, 0.046] | 51% | 0.918 | 1 |
| Covertype | infidelity | V1 SG vs Direct SG | 0.013 [-0.053, 0.078] | 49% | 0.872 | 1 |
| Covertype | infidelity | V2 IG vs V1 IG | -0.686 [-1.930, 0.598] | 57% | 0.152 | 1 |
| Covertype | infidelity | V3 IG vs V1 IG | 0.252 [-0.667, 1.142] | 50% | 0.377 | 1 |
| Covertype | infidelity (opt scaled) | V1 IG vs V0 IG | -0.025 [-0.983, 0.912] | 57% | 0.592 | 1 |
| Covertype | infidelity (opt scaled) | V1 SG×in vs V0 SG×in | 0.065 [-0.005, 0.146] | 46% | 0.355 | 1 |
| Covertype | infidelity (opt scaled) | V1 SG vs V0 SG | 0.011 [-0.038, 0.065] | 51% | 0.693 | 1 |
| Covertype | infidelity (opt scaled) | V1 Grad×in vs V0 Grad×in | -0.267 [-0.583, 0.053] | 61% | 0.0679 | 0.611 |
| Covertype | infidelity (opt scaled) | V1 IG vs LIME-linear (σ=0.5) | 0.246 [-1.329, 1.793] | 52% | 0.834 | 1 |
| Covertype | infidelity (opt scaled) | V0 IG vs LIME-linear (σ=0.5) | 0.271 [-1.185, 1.741] | 54% | 0.618 | 1 |
| Covertype | infidelity (opt scaled) | V1 SG×in vs LIME-linear (σ=0.5) | 1.627 [0.768, 2.619] | 32% | 1.09e-05 | 0.000131 |
| Covertype | infidelity (opt scaled) | V1 IG vs Direct IG | 1.616 [0.420, 2.795] | 33% | 1.41e-05 | 0.000155 |
| Covertype | infidelity (opt scaled) | V0 IG vs Direct IG | 1.641 [0.611, 2.759] | 25% | 4.9e-07 | 6.37e-06 |
| Covertype | infidelity (opt scaled) | V1 SG×in vs Direct SG×in | 0.023 [-0.010, 0.063] | 49% | 0.479 | 1 |
| Covertype | infidelity (opt scaled) | V1 SG vs Direct SG | -0.003 [-0.028, 0.023] | 61% | 0.0582 | 0.582 |
| Covertype | infidelity (opt scaled) | V2 IG vs V1 IG | -0.368 [-0.895, 0.135] | 55% | 0.196 | 1 |
| Covertype | infidelity (opt scaled) | V3 IG vs V1 IG | 0.478 [0.011, 0.987] | 49% | 0.36 | 1 |
