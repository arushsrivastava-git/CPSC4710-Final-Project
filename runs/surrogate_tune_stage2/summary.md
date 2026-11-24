# surrogate_tune_stage2: summary

{'breast_cancer': 10, 'covtype_binary': 10, 'magic': 10, 'spambase': 10} points per dataset, sigma [np.float64(0.5)], checkpoint seed(s) [np.int64(0)]. Means over points within a dataset, then equally over datasets. Reference `default` has R^2 0.9878. **Selection: score = gcos among configs with R^2 >= ref - 0.002; ties within 0.002.** `wide_*` = held-out samples from a 2x wider cloud (not used for selection); `cap` = share of fits that hit the epoch cap.

| config | variant | lam | mu | lr | max ep | R^2 | gcos | grad rel err | class agree | path gcos | wide R^2 | wide gcos | R^2<0.9 | gcos<0.8 | cap | epochs | train s | eligible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `linear` | linear | nan | nan | nan | - | 0.7240 | 0.7029 | 0.5633 | 0.8854 | 0.489 | 0.573 | 0.703 | 50.0% | 50.0% | - | - | 0.0 | - |
| `default` | v0 | 0 | 0 | 0.003 | 600 | 0.9878 | 0.9744 | 0.1277 | 0.9833 | 0.864 | 0.935 | 0.913 | 2.5% | 0.0% | 0% | 273 | 13.5 | - |
| `v1_lr=0.01` (tied) | v1 | 10 | 0 | 0.01 | 600 | 0.9972 | 0.9925 | 0.0629 | 0.9930 | 0.934 | 0.970 | 0.949 | 0.0% | 0.0% | 42% | 412 | 41.0 | yes |
| `v1_ep=1200` **(selected)** | v1 | 10 | 0 | 0.003 | 1200 | 0.9973 | 0.9927 | 0.0627 | 0.9931 | 0.939 | 0.969 | 0.950 | 0.0% | 0.0% | 2% | 659 | 62.2 | yes |
| `v2_lr=0.01` **(selected)** | v2 | 10 | 0 | 0.01 | 600 | 0.9968 | 0.9921 | 0.0680 | 0.9926 | 0.931 | 0.966 | 0.949 | 0.0% | 0.0% | 50% | 457 | 42.1 | yes |
| `v2_ep=1200` (tied) | v2 | 10 | 0 | 0.003 | 1200 | 0.9966 | 0.9920 | 0.0706 | 0.9923 | 0.927 | 0.966 | 0.948 | 0.0% | 0.0% | 5% | 699 | 68.5 | yes |
| `v3_mu=0.1` (tied) | v3 | 10 | 0.1 | 0.003 | 600 | 0.9972 | 0.9926 | 0.0632 | 0.9929 | 0.939 | 0.969 | 0.950 | 0.0% | 0.0% | 48% | 464 | 154.4 | yes |
| `v3_mu=1` (tied) | v3 | 10 | 1 | 0.003 | 600 | 0.9972 | 0.9925 | 0.0633 | 0.9929 | 0.937 | 0.968 | 0.949 | 0.0% | 0.0% | 52% | 480 | 155.6 | yes |
| `v3_mu=10` **(selected)** | v3 | 10 | 10 | 0.003 | 600 | 0.9972 | 0.9924 | 0.0643 | 0.9925 | 0.941 | 0.969 | 0.950 | 0.0% | 0.0% | 30% | 466 | 142.1 | yes |
| `v1_lam=10` (tied) | v1 | 10 | 0 | 0.003 | 600 | 0.9973 | 0.9927 | 0.0629 | 0.9931 | 0.939 | 0.969 | 0.950 | 0.0% | 0.0% | 50% | 486 | 81.5 | yes |
| `v2_lam=10` (tied) | v2 | 10 | 0 | 0.003 | 600 | 0.9966 | 0.9919 | 0.0709 | 0.9922 | 0.927 | 0.966 | 0.948 | 0.0% | 0.0% | 50% | 501 | 245.3 | yes |

**Selected v1: `v1_ep=1200`** (gcos 0.9927, R^2 0.9973)
**Selected v2: `v2_lr=0.01`** (gcos 0.9921, R^2 0.9968)
**Selected v3: `v3_mu=10`** (gcos 0.9924, R^2 0.9972)
