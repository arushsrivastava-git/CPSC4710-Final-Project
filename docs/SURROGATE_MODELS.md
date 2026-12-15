# Saved surrogate models: guide for the interpretability experiments

What exists, where, how to load it, and what you may and may not assume. Fidelity numbers for these models are in
`docs/SURROGATE_REPORT.md`; the hyperparameters are frozen in `configs/surrogate_v{0,1,2,3}.yaml`.

## 1. What a file is

One file = one surrogate `g` of **one target ResNet's positive-class logit** around **one test point `x0`**, trained on a Gaussian
neighborhood `z = x0 + 0.5 * eps` (standardized feature units, eps ~ N(0, I)). Four variants per point, same point, same neighborhood
samples and same init seed, so they are directly comparable:

| variant | trained to match | role |
|---|---|---|
| `v0` | outputs only | distillation baseline |
| `v1` | outputs + input gradients (Sobolev, lambda 10) | the project's main method |
| `v2` | outputs + gradient *direction* (cosine, lambda 10) | alternative gradient loss |
| `v3` | `v1` + distribution-matching term (MMD on probabilities, mu 10) | **my own definition, not agreed by the group (D41)**; shown to give no benefit over `v1` (D53) |

## 2. What exists

`artifacts/surrogates/<dataset>/ck0/sigma0.5/<variant>/pt<row>.pt`, about 170 KB each, 1,544 files, 326 MB in total.

| dataset (`<dataset>` folder) | test points | which |
|---|---|---|
| `breast_cancer` | 86 (all of the test split) | |
| `spambase` | 100 | random subset of the test split, `rng_seed` 0 |
| `magic` | 100 | same |
| `covtype_binary` | 100 | same |

`<row>` is the row index in the **test split** of the standardized data (`X_test[row]`). These are the same points the baselines
(`runs/baselines*`) were scored on, so surrogate-based explanations can be compared with the baseline explanations point by point.

Only ResNet checkpoint **seed 0** and **sigma 0.5** are saved. Seeds 1 and 2 were scored (30 points per dataset, see the report) but
not saved. Any other point, sigma or seed can be regenerated (section 6).

## 3. Loading

```python
import torch
from src.surrogates.store import list_points, load_surrogate_for, load_target_and_point

pts = list_points("magic", "v1")                       # test rows that have a model (same list for all four variants)
g, ck = load_surrogate_for("magic", pts[0], "v1")      # g: nn.Module in eval mode; ck: checkpoint dict
f, x0 = load_target_and_point("magic", pts[0])         # the ResNet being explained (eval mode) and the point x0 (np, shape (d,))

z = torch.as_tensor(x0[None], dtype=torch.float32).requires_grad_(True)
g(z)         # (1,) positive-class logit of the surrogate
f(z)         # the target's logit at the same input
grad_g, = torch.autograd.grad(g(z).sum(), z)       # works: g is differentiable w.r.t. its input
```

`ck` holds `state_dict`, `cfg`, `d`, `x0`, `sigma`, `f_mean`, `f_std` and `meta` (dataset, point index, target run, seeds, sizes).
`ck["x0"]` equals the `x0` returned by `load_target_and_point` up to float32 rounding (about 6e-8). For labels, feature names or the scaler call
`src.data.datasets.prepare_data` directly (the store helper deliberately does not wrap it).

## 4. Conventions you can rely on

- **Input space:** the *standardized* features, the same space the ResNet takes. Do not feed raw features. `g` and `f` take a `(B, d)` float32 tensor.
- **Output:** one **logit** of the positive class per row, shape `(B,)`. Not a probability. Apply `sigmoid` yourself if you need one (the V3 term works on `sigmoid(g)`).
- **Differentiable:** gradients w.r.t. the input exist and are what V1/V2/V3 were trained to match. Double backward works (SiLU, no ReLU kinks).
- **Where it is valid:** it was trained on the ball around `x0` with sigma 0.5 and checked on a 2x wider cloud and on the straight path from the
  zero baseline to `x0`. Fidelity is **worst far from `x0`**, especially on Covertype (see the robustness section of the report). IG with a
  zero baseline integrates over that path, so treat path fidelity as the relevant number for IG on the surrogate, not neighborhood fidelity.
- **Internals:** inputs are rescaled to `(z - x0) / sigma` inside the model and the output is un-standardized with `f_mean`, `f_std`; you do not need to do either.
- **Training time in `meta`** (`train_seconds`) is wall time while the machine was heavily loaded and is not a cost measurement (D49). Use the cost table in the report.

## 5. Which variant to use

Fidelity is essentially the same for V1, V2 and V3 (differences below the noise, report section 4); all three are clearly better than V0
on MAGIC and Covertype and tied with it on the near-linear datasets. Suggested default for the interpretability work: **V1** as the
main surrogate, **V0** as its output-only control (that comparison is RQ1). Use V2/V3 only if the group wants them in the study.
Every variant passes the project's fidelity gate (R^2 >= 0.9 and gradient cosine >= 0.8) on 100% of these test points, so the gate does
not exclude any point; check the strict gate and per-point numbers in `report/tables/surrogate_pass_rates.md` if you want a stricter filter.

Per-point fidelity numbers (R^2, gradient cosine, path and wide-cloud versions, target logit at `x0`) are in
`runs/surrogates_final_ck0/per_point.csv`, keyed by `dataset`, `point` (the same `<row>`) and `config` (`v0`..`v3`, `linear`).

## 6. Regenerating or extending

```bash
# everything saved here (took 19 h of wall time under heavy machine load; see the cost table in the report for per-fit cost on an idle core):
python scripts/run_surrogate_ablation.py --config configs/surrogates_final_ck0.yaml
```

Edit a copy of that config to change `checkpoint_seed`, `sigmas`, `n_points`, `rng_seed` or `save_models_dir`. Do **not** edit the frozen
`configs/surrogate_v*.yaml`. Training is deterministic given the seeds (the runner derives each fit's seed from the point), so a regenerated
model matches the saved one up to floating-point differences between machines. The test suite checks the round trip (`tests/test_surrogate_store.py`).

## 7. Sharing the files

`artifacts/` is git-ignored (326 MB). The ResNet-seed-0 models (all four datasets, V0-V3, 1,544 files) are rebuilt from code with
`./reproduce.sh surrogates0` (same frozen configs and seeds; about an hour on an 8-10-core laptop), which writes them under
`artifacts/surrogates/...`. No code change is needed
(`DEFAULT_ROOT` points there; pass `root=` to use another folder). The ResNet-seed-1/2 V0/V1 models used by
`scripts/run_multiseed_explainers.py` are re-created by `./reproduce.sh surrogates`
(`configs/surrogates_nonlinear_ck{1,2}.yaml`).
Everything in it can be regenerated from the repo, so losing it is an inconvenience, not a loss.
