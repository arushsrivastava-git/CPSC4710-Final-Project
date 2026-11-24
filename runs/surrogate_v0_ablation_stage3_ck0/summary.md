# surrogate_v0_ablation_stage3_ck0: summary

{'breast_cancer': 20, 'covtype_binary': 20, 'magic': 20, 'spambase': 20} points per dataset; sigma [np.float64(0.5)]; 1 init seed(s). Metrics are held-out neighborhood means, averaged over points within a dataset and then equally over datasets. `path_*` are along the segment x'=0 -> x0. **Selection score = gcos.**

| config | depth | width | act | drop | wd | lr | epochs | R^2 | gcos | grad rel err | class agree | path R^2 | path gcos | R^2<0.9 | gcos<0.8 | params | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `default` | 3 | 64 | softplus | 0 | 0.0001 | 0.003 | 300 | 0.9858 | 0.9649 | 0.1551 | 0.9783 | 0.383 | 0.857 | 0.0% | 0.0% | 10161 | 6.9 |
| `stage2_winner` **(selected)** | 4 | 128 | silu | 0 | 0.0001 | 0.003 | 600 | 0.9913 | 0.9785 | 0.1201 | 0.9851 | 0.613 | 0.895 | 0.0% | 0.0% | 53217 | 9.5 |

Best score 0.9785; tie band 0.002; configs in the band: `stage2_winner`. **Selected: `stage2_winner`** (highest R^2, then fewest parameters, among the tied).
