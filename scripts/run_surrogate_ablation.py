"""Fit V0 (output-distillation) MLP surrogates for many hyperparameter configs and score them.

For every (dataset, point) and every surrogate config:
  1. build the Gaussian neighborhood around x0 (same samples for every config: paired design),
     query the target ResNet for logits and input gradients,
  2. train a V0 MLP on `n_train` samples, early-stopping on `n_val` further samples,
  3. score it on `n_eval` independent held-out samples and on the straight path x' -> x0:
     output R^2, gradient cosine, relative gradient error, class agreement, ...

Config space (see configs/surrogate_*.yaml):
  default : the base hyperparameters
  ofat    : one factor at a time, each level replaces that factor in the default
  grid    : full product of the listed factor levels (stage 2, around the stage-1 winners)
  extra   : explicit named configs
Optional keys: configs_from_files {name: path to a frozen configs/surrogate_*.yaml}, point_stride (use every k-th point of the n_points draw), wide_factor / n_wide (extra held-out cloud at wide_factor*sigma), linear_baseline (add a LIME-style
ridge row named `linear`), save_models_dir (write every fitted surrogate with src.surrogates.mlp.save_surrogate).
Points come from the validation split (`points_from: val`) during tuning, so the test points used
for the final evaluation are never touched; `points_from: test` is for the final confirmation.

No explainer (IG, SmoothGrad, ...) and no fid+/fid- is run here.

Usage: .venv/bin/python scripts/run_surrogate_ablation.py --config configs/surrogate_ablation_stage1.yaml
Outputs in runs/<run_name>/: config.yaml, environment.json, per_point.csv
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.datasets import prepare_data  # noqa: E402
from src.models.tab_resnet import load_checkpoint  # noqa: E402
from src.neighborhoods import sample_neighborhood, teacher_signals  # noqa: E402
from src.surrogates.linear import fit_linear_surrogate  # noqa: E402
from src.surrogates.mlp import (  # noqa: E402
    LinearTorch, SurrogateConfig, fidelity_metrics, save_surrogate, train_surrogate, wide_metrics,
)
from src.utils.repro import (  # noqa: E402
    PROJECT_ROOT, config_hash, environment_info, load_config, write_json, write_yaml,
)

_CACHE: dict = {}


def expand_configs(cfg: dict) -> dict[str, dict]:
    """Name -> full SurrogateConfig kwargs, in a stable order (default first)."""
    base = cfg.get("default", {})
    dname = cfg.get("default_name", "default")  # e.g. "v0" for the final run (names the saved-model folder)
    out = {dname: dict(base)} if ("default" in cfg or not cfg.get("configs_from_files")) else {}
    for name, path in (cfg.get("configs_from_files") or {}).items():  # frozen surrogate files: no copy-pasted hyperparameters
        out[name] = dict(load_config(PROJECT_ROOT / path)["surrogate"])
    for factor, levels in (cfg.get("ofat") or {}).items():
        for lv in levels:
            out[f"{factor}={lv}"] = base | {factor: lv}
    grid = cfg.get("grid") or {}
    if grid:
        keys = list(grid)
        for combo in itertools.product(*(grid[k] for k in keys)):
            out["|".join(f"{k}={v}" for k, v in zip(keys, combo))] = base | dict(zip(keys, combo))
    for name, over in (cfg.get("extra") or {}).items():
        out[name] = base | over
    # drop duplicates that equal the default (e.g. ofat level == default value) but keep the first name
    seen, uniq = {}, {}
    for name, kw in out.items():
        key = tuple(sorted(kw.items()))
        if key in seen and name != dname:
            continue
        seen[key] = name
        uniq[name] = kw
    return uniq


def _load(ds: str, run: str, ckseed: int, points_from: str):
    key = (ds, run, ckseed, points_from)
    if key not in _CACHE:
        model, ck = load_checkpoint(PROJECT_ROOT / "runs" / run / f"seed_{ckseed}" / "model.pt")
        tcfg = load_config(PROJECT_ROOT / "runs" / run / "config.yaml")["data"]
        data = prepare_data(tcfg["name"], split_seed=tcfg["split_seed"], val_frac=tcfg["val_frac"],
                            test_frac=tcfg["test_frac"], log1p=tcfg.get("log1p", False),
                            max_samples=tcfg.get("max_samples"))
        assert np.array_equal(ck["idx_test"], data.idx_test), f"{ds}: split mismatch"
        X = data.X_val if points_from == "val" else data.X_test
        _CACHE[key] = (model, X)
    return _CACHE[key]


def run_point(task: dict) -> list[dict]:
    import torch
    torch.set_num_threads(1)
    cfg = task["cfg"]
    ds, pi = task["ds"], task["point"]
    model, X = _load(ds, cfg["targets"][ds], cfg["checkpoint_seed"], cfg["points_from"])
    x0 = X[pi]
    sigma = task["sigma"]
    rng = np.random.default_rng([cfg["rng_seed"], int(pi), int(round(sigma * 1000))])
    n_tr, n_va, n_ev = cfg["n_train"], cfg["n_val"], cfg["n_eval"]
    Z = sample_neighborhood(x0, sigma, n_tr + n_va + n_ev, rng)
    f, G = teacher_signals(model, Z)
    Ztr, ftr, Gtr = Z[:n_tr], f[:n_tr], G[:n_tr]
    Zva, fva, Gva = Z[n_tr : n_tr + n_va], f[n_tr : n_tr + n_va], G[n_tr : n_tr + n_va]
    Zev, fev, Gev = Z[n_tr + n_va :], f[n_tr + n_va :], G[n_tr + n_va :]
    alphas = np.linspace(0.0, 1.0, cfg["n_path"] + 1)[1:]
    Zp = alphas[:, None] * x0[None, :]
    fp, Gp = teacher_signals(model, Zp)
    f0, G0 = teacher_signals(model, x0[None, :])
    wide = None
    if cfg.get("wide_factor"):  # extrapolation check on a wider cloud (separate RNG stream: other draws unchanged)
        wr = np.random.default_rng([cfg["rng_seed"], int(pi), int(round(sigma * 1000)), 7])
        Zw = sample_neighborhood(x0, sigma * cfg["wide_factor"], cfg.get("n_wide", 2000), wr)
        wide = (Zw, *teacher_signals(model, Zw))
    pt_info = {"f0": float(f0[0]), "target_gnorm0": float(np.linalg.norm(G0[0])),
               "target_gnorm_mean": float(np.linalg.norm(Gev, axis=1).mean()), "target_logit_mean": float(fev.mean())}
    save_dir = cfg.get("save_models_dir")
    rows = []

    def record(name, surr, info, scfg_dict, init_seed):
        m = fidelity_metrics(surr, x0, float(f0[0]), G0[0], Zev, fev, Gev, Zp, fp, Gp)
        if wide is not None:
            m |= wide_metrics(surr, *wide)
        rows.append({"dataset": ds, "point": int(pi), "sigma": sigma, "config": name, "init_seed": init_seed,
                     "ckpt_seed": cfg["checkpoint_seed"], **{f"cfg_{k}": v for k, v in scfg_dict.items()},
                     **pt_info, **info, **m})

    if cfg.get("linear_baseline"):  # LIME-style ridge on the same 5,000 samples (README 5.4), uniform weights
        lin = fit_linear_surrogate(Z[: n_tr + n_va], f[: n_tr + n_va], x0, alpha=cfg.get("ridge_alpha", 1e-3))
        record("linear", LinearTorch(lin.w, lin.b), {"train_seconds": 0.0, "n_params": len(lin.w) + 1},
               {"variant": "linear"}, 0)
    for name, kw in task["configs"].items():
        scfg = SurrogateConfig(**kw)
        for init_seed in range(cfg["init_seeds"]):
            sur, info = train_surrogate(scfg, x0, sigma, Ztr, ftr, Gtr, Zva, fva, Gva, seed=1000 * init_seed + int(pi))
            record(name, sur, info, scfg.as_dict(), init_seed)
            if save_dir and init_seed == 0:
                d = Path(save_dir) / ds / f"ck{cfg['checkpoint_seed']}" / f"sigma{sigma:g}" / name
                d.mkdir(parents=True, exist_ok=True)
                save_surrogate(d / f"pt{int(pi)}.pt", sur, scfg,
                               meta={"dataset": ds, "target_run": cfg["targets"][ds], "ckpt_seed": cfg["checkpoint_seed"],
                                     "split": cfg["points_from"], "point_index": int(pi), "sigma": sigma, "config_name": name,
                                     "target_logit_at_x0": float(f0[0]), "seed": 1000 * init_seed + int(pi),
                                     "rng_seed": cfg["rng_seed"], "n_train": n_tr, "n_val": n_va,
                                     "train_seconds": info["train_seconds"], "epochs_run": info["epochs_run"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = PROJECT_ROOT / "runs" / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    write_yaml(cfg, out / "config.yaml")
    write_json(environment_info() | {"config_hash": config_hash(cfg)}, out / "environment.json")
    configs = expand_configs(cfg)
    print(f"{len(configs)} surrogate configs", flush=True)

    tasks = []
    for ds, run in cfg["targets"].items():
        _, X = _load(ds, run, cfg["checkpoint_seed"], cfg["points_from"])
        pts = np.sort(np.random.default_rng(cfg["rng_seed"]).choice(len(X), size=min(cfg["n_points"], len(X)), replace=False))
        pts = pts[:: cfg.get("point_stride", 1)]  # e.g. 2 = every other point of the same draw (keeps pairing with a full run)
        for sigma in cfg["sigmas"]:
            tasks += [{"cfg": cfg, "ds": ds, "point": int(p), "sigma": sigma, "configs": configs} for p in pts]
    print(f"{len(tasks)} (dataset, point, sigma) tasks", flush=True)

    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers or cfg.get("workers", 8)) as ex:
        for i, r in enumerate(ex.map(run_point, tasks, chunksize=1)):
            rows += r
            if (i + 1) % 10 == 0 or i + 1 == len(tasks):
                print(f"  {i + 1}/{len(tasks)} tasks, {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(out / "per_point.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "per_point.csv", index=False)
    print(f"done in {time.time() - t0:.0f}s -> {out / 'per_point.csv'}")


if __name__ == "__main__":
    main()
