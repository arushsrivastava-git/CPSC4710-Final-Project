# surrogate_v0_ablation_stage2: summary

{'breast_cancer': 20, 'covtype_binary': 20, 'magic': 20, 'spambase': 20} points per dataset; sigma [np.float64(0.5)]; 1 init seed(s). Metrics are held-out neighborhood means, averaged over points within a dataset and then equally over datasets. `path_*` are along the segment x'=0 -> x0. **Selection score = gcos.**

| config | depth | width | act | drop | wd | lr | epochs | R^2 | gcos | grad rel err | class agree | path R^2 | path gcos | R^2<0.9 | gcos<0.8 | params | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `default` | 3 | 64 | softplus | 0 | 0.0001 | 0.003 | 300 | 0.9825 | 0.9607 | 0.1582 | 0.9768 | 0.252 | 0.850 | 5.0% | 1.2% | 10161 | 453.8 |
| `depth=3|width=64|activation=silu|lr=0.003|max_epochs=600` | 3 | 64 | silu | 0 | 0.0001 | 0.003 | 600 | 0.9872 | 0.9713 | 0.1355 | 0.9818 | 0.296 | 0.870 | 1.2% | 0.0% | 10161 | 441.4 |
| `depth=3|width=64|activation=silu|lr=0.01|max_epochs=600` | 3 | 64 | silu | 0 | 0.0001 | 0.01 | 600 | 0.9873 | 0.9714 | 0.1338 | 0.9824 | 0.182 | 0.870 | 1.2% | 1.2% | 10161 | 307.2 |
| `depth=3|width=64|activation=gelu|lr=0.003|max_epochs=600` | 3 | 64 | gelu | 0 | 0.0001 | 0.003 | 600 | 0.9866 | 0.9704 | 0.1407 | 0.9819 | 0.372 | 0.868 | 2.5% | 1.2% | 10161 | 397.6 |
| `depth=3|width=64|activation=gelu|lr=0.01|max_epochs=600` | 3 | 64 | gelu | 0 | 0.0001 | 0.01 | 600 | 0.9862 | 0.9694 | 0.1423 | 0.9818 | 0.514 | 0.869 | 3.8% | 1.2% | 10161 | 278.6 |
| `depth=3|width=128|activation=silu|lr=0.003|max_epochs=600` (tied) | 3 | 128 | silu | 0 | 0.0001 | 0.003 | 600 | 0.9888 | 0.9744 | 0.1272 | 0.9832 | 0.557 | 0.878 | 0.0% | 0.0% | 36705 | 538.1 |
| `depth=3|width=128|activation=silu|lr=0.01|max_epochs=600` (tied) | 3 | 128 | silu | 0 | 0.0001 | 0.01 | 600 | 0.9888 | 0.9737 | 0.1269 | 0.9836 | 0.564 | 0.884 | 1.2% | 0.0% | 36705 | 508.1 |
| `depth=3|width=128|activation=gelu|lr=0.003|max_epochs=600` (tied) | 3 | 128 | gelu | 0 | 0.0001 | 0.003 | 600 | 0.9880 | 0.9734 | 0.1344 | 0.9828 | 0.249 | 0.876 | 1.2% | 0.0% | 36705 | 429.3 |
| `depth=3|width=128|activation=gelu|lr=0.01|max_epochs=600` | 3 | 128 | gelu | 0 | 0.0001 | 0.01 | 600 | 0.9881 | 0.9725 | 0.1351 | 0.9832 | 0.580 | 0.883 | 1.2% | 1.2% | 36705 | 439.1 |
| `depth=4|width=64|activation=silu|lr=0.003|max_epochs=600` | 4 | 64 | silu | 0 | 0.0001 | 0.003 | 600 | 0.9874 | 0.9717 | 0.1339 | 0.9823 | 0.257 | 0.870 | 1.2% | 0.0% | 14321 | 503.6 |
| `depth=4|width=64|activation=silu|lr=0.01|max_epochs=600` | 4 | 64 | silu | 0 | 0.0001 | 0.01 | 600 | 0.9873 | 0.9713 | 0.1339 | 0.9825 | 0.546 | 0.885 | 1.2% | 1.2% | 14321 | 351.1 |
| `depth=4|width=64|activation=gelu|lr=0.003|max_epochs=600` | 4 | 64 | gelu | 0 | 0.0001 | 0.003 | 600 | 0.9866 | 0.9710 | 0.1390 | 0.9821 | 0.315 | 0.868 | 1.2% | 0.0% | 14321 | 389.9 |
| `depth=4|width=64|activation=gelu|lr=0.01|max_epochs=600` | 4 | 64 | gelu | 0 | 0.0001 | 0.01 | 600 | 0.9865 | 0.9700 | 0.1415 | 0.9822 | 0.416 | 0.876 | 2.5% | 1.2% | 14321 | 381.5 |
| `depth=4|width=128|activation=silu|lr=0.003|max_epochs=600` **(selected)** | 4 | 128 | silu | 0 | 0.0001 | 0.003 | 600 | 0.9890 | 0.9749 | 0.1248 | 0.9838 | 0.439 | 0.874 | 1.2% | 0.0% | 53217 | 834.4 |
| `depth=4|width=128|activation=silu|lr=0.01|max_epochs=600` (tied) | 4 | 128 | silu | 0 | 0.0001 | 0.01 | 600 | 0.9887 | 0.9740 | 0.1265 | 0.9841 | 0.505 | 0.894 | 1.2% | 0.0% | 53217 | 533.7 |
| `depth=4|width=128|activation=gelu|lr=0.003|max_epochs=600` (tied) | 4 | 128 | gelu | 0 | 0.0001 | 0.003 | 600 | 0.9884 | 0.9743 | 0.1316 | 0.9831 | 0.412 | 0.873 | 1.2% | 0.0% | 53217 | 703.8 |
| `depth=4|width=128|activation=gelu|lr=0.01|max_epochs=600` | 4 | 128 | gelu | 0 | 0.0001 | 0.01 | 600 | 0.9879 | 0.9727 | 0.1355 | 0.9833 | 0.561 | 0.881 | 1.2% | 1.2% | 53217 | 537.3 |

Best score 0.9749; tie band 0.002; configs in the band: `depth=4|width=128|activation=silu|lr=0.003|max_epochs=600`, `depth=3|width=128|activation=silu|lr=0.01|max_epochs=600`, `depth=3|width=128|activation=silu|lr=0.003|max_epochs=600`, `depth=4|width=128|activation=silu|lr=0.01|max_epochs=600`, `depth=4|width=128|activation=gelu|lr=0.003|max_epochs=600`, `depth=3|width=128|activation=gelu|lr=0.003|max_epochs=600`. **Selected: `depth=4|width=128|activation=silu|lr=0.003|max_epochs=600`** (highest R^2, then fewest parameters, among the tied).
