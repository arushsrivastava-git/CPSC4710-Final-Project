All baseline and surrogate explainers evaluated on target ResNet (seed 0).

| dataset | method_id | method | n | fid+ mean [95% CI] | fid+ median | fid- mean [95% CI] | fid- median |
|---|---|---|---|---|---|---|---|
| Breast Cancer | ig | Direct IG | 86 | 3.95 [3.65, 4.25] | 4.23 | 0.38 [0.32, 0.45] | 0.35 |
| Breast Cancer | smoothgrad_x_input | Direct SG×in | 86 | 3.78 [3.49, 4.07] | 4.11 | 0.46 [0.39, 0.52] | 0.46 |
| Breast Cancer | smoothgrad | Direct SG | 86 | 3.47 [3.19, 3.73] | 3.68 | 0.62 [0.52, 0.70] | 0.63 |
| Breast Cancer | grad_x_input | Direct Grad×in | 86 | 3.77 [3.47, 4.04] | 4.04 | 0.47 [0.40, 0.53] | 0.47 |
| Breast Cancer | lime_linear@0.25 | LIME-linear σ=0.25 | 86 | 3.78 [3.49, 4.07] | 4.10 | 0.46 [0.39, 0.53] | 0.47 |
| Breast Cancer | lime_linear@0.5 | LIME-linear σ=0.5 | 86 | 3.83 [3.53, 4.11] | 4.15 | 0.44 [0.38, 0.50] | 0.44 |
| Breast Cancer | random | Random | 86 | 1.90 [1.70, 2.08] | 1.97 | 1.85 [1.67, 2.03] | 1.83 |
| Breast Cancer | v0_ig | V0 IG | 86 | 3.89 [3.59, 4.18] | 4.21 | 0.40 [0.34, 0.47] | 0.38 |
| Breast Cancer | v0_smoothgrad_x_input | V0 SG×in | 86 | 3.79 [3.50, 4.08] | 4.11 | 0.45 [0.39, 0.52] | 0.46 |
| Breast Cancer | v0_smoothgrad | V0 SG | 86 | 3.48 [3.21, 3.75] | 3.70 | 0.61 [0.52, 0.69] | 0.58 |
| Breast Cancer | v0_grad_x_input | V0 Grad×in | 86 | 3.77 [3.48, 4.05] | 4.09 | 0.46 [0.40, 0.53] | 0.46 |
| Breast Cancer | v1_ig | V1 IG | 86 | 3.91 [3.61, 4.19] | 4.30 | 0.40 [0.34, 0.46] | 0.38 |
| Breast Cancer | v1_smoothgrad_x_input | V1 SG×in | 86 | 3.78 [3.49, 4.06] | 4.11 | 0.46 [0.39, 0.52] | 0.46 |
| Breast Cancer | v1_smoothgrad | V1 SG | 86 | 3.47 [3.20, 3.73] | 3.68 | 0.62 [0.52, 0.71] | 0.63 |
| Breast Cancer | v1_grad_x_input | V1 Grad×in | 86 | 3.77 [3.47, 4.05] | 4.04 | 0.47 [0.40, 0.53] | 0.46 |
| Breast Cancer | v2_ig | V2 IG | 86 | 3.90 [3.60, 4.19] | 4.26 | 0.40 [0.34, 0.46] | 0.39 |
| Breast Cancer | v2_smoothgrad_x_input | V2 SG×in | 86 | 3.78 [3.49, 4.06] | 4.11 | 0.46 [0.39, 0.52] | 0.46 |
| Breast Cancer | v2_smoothgrad | V2 SG | 86 | 3.47 [3.20, 3.72] | 3.68 | 0.62 [0.53, 0.70] | 0.63 |
| Breast Cancer | v2_grad_x_input | V2 Grad×in | 86 | 3.76 [3.47, 4.04] | 4.03 | 0.47 [0.40, 0.53] | 0.46 |
| Breast Cancer | v3_ig | V3 IG | 86 | 3.91 [3.60, 4.20] | 4.28 | 0.40 [0.33, 0.46] | 0.38 |
| Breast Cancer | v3_smoothgrad_x_input | V3 SG×in | 86 | 3.78 [3.49, 4.08] | 4.11 | 0.46 [0.39, 0.52] | 0.46 |
| Breast Cancer | v3_smoothgrad | V3 SG | 86 | 3.47 [3.20, 3.73] | 3.68 | 0.62 [0.53, 0.71] | 0.63 |
| Breast Cancer | v3_grad_x_input | V3 Grad×in | 86 | 3.76 [3.48, 4.04] | 4.04 | 0.47 [0.40, 0.53] | 0.46 |
| Spambase | ig | Direct IG | 100 | 3.70 [3.30, 4.08] | 3.86 | 0.14 [0.07, 0.20] | 0.07 |
| Spambase | smoothgrad_x_input | Direct SG×in | 100 | 3.61 [3.23, 3.99] | 3.67 | 0.18 [0.11, 0.25] | 0.10 |
| Spambase | smoothgrad | Direct SG | 100 | 2.87 [2.55, 3.18] | 3.01 | 0.70 [0.56, 0.83] | 0.58 |
| Spambase | grad_x_input | Direct Grad×in | 100 | 3.61 [3.23, 3.99] | 3.60 | 0.18 [0.12, 0.25] | 0.10 |
| Spambase | lime_linear@0.25 | LIME-linear σ=0.25 | 100 | 3.62 [3.23, 4.00] | 3.67 | 0.18 [0.11, 0.25] | 0.11 |
| Spambase | lime_linear@0.5 | LIME-linear σ=0.5 | 100 | 3.63 [3.24, 4.00] | 3.69 | 0.16 [0.10, 0.23] | 0.11 |
| Spambase | random | Random | 100 | 1.82 [1.59, 2.06] | 1.89 | 1.76 [1.52, 1.99] | 1.61 |
| Spambase | v0_ig | V0 IG | 100 | 3.69 [3.30, 4.09] | 3.84 | 0.15 [0.09, 0.22] | 0.08 |
| Spambase | v0_smoothgrad_x_input | V0 SG×in | 100 | 3.61 [3.23, 4.00] | 3.69 | 0.18 [0.11, 0.25] | 0.10 |
| Spambase | v0_smoothgrad | V0 SG | 100 | 2.88 [2.56, 3.20] | 3.00 | 0.69 [0.56, 0.82] | 0.56 |
| Spambase | v0_grad_x_input | V0 Grad×in | 100 | 3.61 [3.24, 3.99] | 3.61 | 0.18 [0.11, 0.25] | 0.10 |
| Spambase | v1_ig | V1 IG | 100 | 3.70 [3.29, 4.10] | 3.83 | 0.15 [0.08, 0.21] | 0.09 |
| Spambase | v1_smoothgrad_x_input | V1 SG×in | 100 | 3.61 [3.23, 4.00] | 3.66 | 0.18 [0.11, 0.25] | 0.10 |
| Spambase | v1_smoothgrad | V1 SG | 100 | 2.87 [2.54, 3.17] | 3.01 | 0.70 [0.57, 0.83] | 0.58 |
| Spambase | v1_grad_x_input | V1 Grad×in | 100 | 3.61 [3.22, 3.99] | 3.59 | 0.18 [0.11, 0.25] | 0.10 |
| Spambase | v2_ig | V2 IG | 100 | 3.69 [3.29, 4.07] | 3.85 | 0.15 [0.09, 0.21] | 0.09 |
| Spambase | v2_smoothgrad_x_input | V2 SG×in | 100 | 3.61 [3.23, 3.99] | 3.67 | 0.18 [0.11, 0.25] | 0.10 |
| Spambase | v2_smoothgrad | V2 SG | 100 | 2.87 [2.55, 3.18] | 3.02 | 0.70 [0.56, 0.83] | 0.58 |
| Spambase | v2_grad_x_input | V2 Grad×in | 100 | 3.61 [3.21, 3.99] | 3.59 | 0.18 [0.12, 0.25] | 0.10 |
| Spambase | v3_ig | V3 IG | 100 | 3.70 [3.30, 4.10] | 3.88 | 0.15 [0.09, 0.21] | 0.09 |
| Spambase | v3_smoothgrad_x_input | V3 SG×in | 100 | 3.61 [3.23, 3.99] | 3.67 | 0.18 [0.11, 0.25] | 0.10 |
| Spambase | v3_smoothgrad | V3 SG | 100 | 2.87 [2.54, 3.18] | 3.01 | 0.70 [0.56, 0.83] | 0.58 |
| Spambase | v3_grad_x_input | V3 Grad×in | 100 | 3.61 [3.22, 3.99] | 3.60 | 0.18 [0.11, 0.25] | 0.10 |
| MAGIC | ig | Direct IG | 100 | 3.90 [3.10, 4.67] | 4.28 | 0.54 [0.22, 0.84] | 0.62 |
| MAGIC | smoothgrad_x_input | Direct SG×in | 100 | 3.73 [3.05, 4.40] | 4.38 | 0.79 [0.40, 1.13] | 0.76 |
| MAGIC | smoothgrad | Direct SG | 100 | 3.32 [2.63, 3.98] | 3.87 | 1.25 [0.81, 1.65] | 1.67 |
| MAGIC | grad_x_input | Direct Grad×in | 100 | 3.42 [2.75, 4.09] | 4.01 | 1.20 [0.88, 1.52] | 1.11 |
| MAGIC | lime_linear@0.25 | LIME-linear σ=0.25 | 100 | 3.74 [3.08, 4.40] | 4.36 | 0.95 [0.64, 1.25] | 1.00 |
| MAGIC | lime_linear@0.5 | LIME-linear σ=0.5 | 100 | 3.54 [2.86, 4.22] | 4.27 | 0.94 [0.67, 1.22] | 0.79 |
| MAGIC | random | Random | 100 | 2.36 [1.81, 2.87] | 2.59 | 2.41 [1.76, 3.07] | 2.17 |
| MAGIC | v0_ig | V0 IG | 100 | 3.92 [3.14, 4.67] | 4.59 | 0.72 [0.29, 1.06] | 0.83 |
| MAGIC | v0_smoothgrad_x_input | V0 SG×in | 100 | 3.72 [3.05, 4.38] | 4.29 | 0.89 [0.56, 1.21] | 0.80 |
| MAGIC | v0_smoothgrad | V0 SG | 100 | 3.29 [2.60, 3.96] | 4.00 | 1.32 [0.90, 1.70] | 1.75 |
| MAGIC | v0_grad_x_input | V0 Grad×in | 100 | 3.50 [2.79, 4.17] | 3.99 | 1.17 [0.85, 1.49] | 1.19 |
| MAGIC | v1_ig | V1 IG | 100 | 3.84 [3.01, 4.61] | 4.71 | 0.54 [0.13, 0.87] | 0.63 |
| MAGIC | v1_smoothgrad_x_input | V1 SG×in | 100 | 3.74 [3.07, 4.40] | 4.41 | 0.78 [0.40, 1.14] | 0.76 |
| MAGIC | v1_smoothgrad | V1 SG | 100 | 3.30 [2.60, 3.98] | 3.82 | 1.26 [0.85, 1.65] | 1.67 |
| MAGIC | v1_grad_x_input | V1 Grad×in | 100 | 3.48 [2.79, 4.16] | 3.97 | 1.20 [0.88, 1.53] | 1.26 |
| MAGIC | v2_ig | V2 IG | 100 | 3.77 [2.96, 4.53] | 4.64 | 0.56 [0.18, 0.90] | 0.60 |
| MAGIC | v2_smoothgrad_x_input | V2 SG×in | 100 | 3.74 [3.06, 4.39] | 4.38 | 0.78 [0.40, 1.14] | 0.76 |
| MAGIC | v2_smoothgrad | V2 SG | 100 | 3.31 [2.64, 3.98] | 3.93 | 1.25 [0.82, 1.65] | 1.67 |
| MAGIC | v2_grad_x_input | V2 Grad×in | 100 | 3.45 [2.78, 4.13] | 4.03 | 1.19 [0.86, 1.53] | 1.12 |
| MAGIC | v3_ig | V3 IG | 100 | 3.81 [3.02, 4.58] | 4.64 | 0.54 [0.17, 0.86] | 0.66 |
| MAGIC | v3_smoothgrad_x_input | V3 SG×in | 100 | 3.75 [3.07, 4.41] | 4.41 | 0.78 [0.40, 1.13] | 0.76 |
| MAGIC | v3_smoothgrad | V3 SG | 100 | 3.30 [2.63, 3.98] | 3.87 | 1.25 [0.84, 1.63] | 1.67 |
| MAGIC | v3_grad_x_input | V3 Grad×in | 100 | 3.46 [2.76, 4.14] | 4.12 | 1.21 [0.88, 1.53] | 1.23 |
| Covertype | ig | Direct IG | 100 | 4.35 [3.66, 5.10] | 3.42 | 0.83 [0.56, 1.10] | 0.72 |
| Covertype | smoothgrad_x_input | Direct SG×in | 100 | 4.09 [3.41, 4.80] | 2.79 | 1.07 [0.79, 1.37] | 0.90 |
| Covertype | smoothgrad | Direct SG | 100 | 3.82 [3.15, 4.50] | 2.97 | 1.53 [1.16, 1.92] | 1.38 |
| Covertype | grad_x_input | Direct Grad×in | 100 | 4.06 [3.37, 4.80] | 3.07 | 1.26 [0.93, 1.60] | 1.11 |
| Covertype | lime_linear@0.25 | LIME-linear σ=0.25 | 100 | 4.17 [3.44, 4.91] | 2.93 | 1.15 [0.84, 1.48] | 1.05 |
| Covertype | lime_linear@0.5 | LIME-linear σ=0.5 | 100 | 4.30 [3.60, 5.02] | 3.39 | 1.00 [0.70, 1.32] | 0.92 |
| Covertype | random | Random | 100 | 2.89 [2.38, 3.44] | 2.43 | 2.62 [2.03, 3.21] | 2.23 |
| Covertype | v0_ig | V0 IG | 100 | 4.26 [3.52, 5.01] | 3.22 | 0.95 [0.69, 1.22] | 0.91 |
| Covertype | v0_smoothgrad_x_input | V0 SG×in | 100 | 4.05 [3.35, 4.77] | 2.84 | 1.12 [0.82, 1.41] | 0.93 |
| Covertype | v0_smoothgrad | V0 SG | 100 | 3.79 [3.10, 4.48] | 2.98 | 1.51 [1.16, 1.89] | 1.22 |
| Covertype | v0_grad_x_input | V0 Grad×in | 100 | 3.97 [3.29, 4.68] | 3.01 | 1.24 [0.90, 1.59] | 0.98 |
| Covertype | v1_ig | V1 IG | 100 | 4.26 [3.56, 4.98] | 3.51 | 0.90 [0.59, 1.22] | 0.64 |
| Covertype | v1_smoothgrad_x_input | V1 SG×in | 100 | 4.09 [3.39, 4.82] | 2.80 | 1.10 [0.81, 1.39] | 0.90 |
| Covertype | v1_smoothgrad | V1 SG | 100 | 3.80 [3.14, 4.52] | 2.97 | 1.56 [1.19, 1.94] | 1.38 |
| Covertype | v1_grad_x_input | V1 Grad×in | 100 | 4.02 [3.33, 4.73] | 2.95 | 1.25 [0.91, 1.62] | 1.07 |
| Covertype | v2_ig | V2 IG | 100 | 4.36 [3.65, 5.10] | 3.58 | 0.91 [0.61, 1.23] | 0.68 |
| Covertype | v2_smoothgrad_x_input | V2 SG×in | 100 | 4.08 [3.40, 4.79] | 2.77 | 1.10 [0.82, 1.39] | 0.90 |
| Covertype | v2_smoothgrad | V2 SG | 100 | 3.82 [3.15, 4.53] | 3.00 | 1.53 [1.16, 1.92] | 1.38 |
| Covertype | v2_grad_x_input | V2 Grad×in | 100 | 3.99 [3.29, 4.74] | 2.79 | 1.24 [0.91, 1.60] | 1.04 |
| Covertype | v3_ig | V3 IG | 100 | 4.34 [3.67, 5.05] | 3.69 | 0.98 [0.64, 1.33] | 0.81 |
| Covertype | v3_smoothgrad_x_input | V3 SG×in | 100 | 4.09 [3.41, 4.80] | 2.80 | 1.09 [0.82, 1.38] | 0.90 |
| Covertype | v3_smoothgrad | V3 SG | 100 | 3.83 [3.15, 4.53] | 2.99 | 1.53 [1.17, 1.91] | 1.38 |
| Covertype | v3_grad_x_input | V3 Grad×in | 100 | 4.05 [3.36, 4.77] | 3.01 | 1.19 [0.86, 1.56] | 1.01 |
