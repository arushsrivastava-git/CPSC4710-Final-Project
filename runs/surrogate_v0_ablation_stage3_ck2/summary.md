# surrogate_v0_ablation_stage3_ck2: summary

{'breast_cancer': 20, 'covtype_binary': 20, 'magic': 20, 'spambase': 20} points per dataset; sigma [np.float64(0.5)]; 1 init seed(s). Metrics are held-out neighborhood means, averaged over points within a dataset and then equally over datasets. `path_*` are along the segment x'=0 -> x0. **Selection score = gcos.**

| config | depth | width | act | drop | wd | lr | epochs | R^2 | gcos | grad rel err | class agree | path R^2 | path gcos | R^2<0.9 | gcos<0.8 | params | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `default` | 3 | 64 | softplus | 0 | 0.0001 | 0.003 | 300 | 0.9884 | 0.9707 | 0.1522 | 0.9814 | 0.719 | 0.900 | 0.0% | 0.0% | 10161 | 6.4 |
| `stage2_winner` **(selected)** | 4 | 128 | silu | 0 | 0.0001 | 0.003 | 600 | 0.9933 | 0.9831 | 0.1170 | 0.9871 | 0.794 | 0.922 | 0.0% | 0.0% | 53217 | 8.7 |

Best score 0.9831; tie band 0.002; configs in the band: `stage2_winner`. **Selected: `stage2_winner`** (highest R^2, then fewest parameters, among the tied).
