"""Run gradient explainers on the saved V0-V3 surrogates and score fid+/fid- against the target ResNet.

Usage:
    .venv/bin/python scripts/run_surrogate_explainers.py --config configs/surrogate_explainers.yaml

Outputs in runs/<run_name>/:
    config.yaml, environment.json, per_point.csv, attributions.npz, summary.csv, summary.md
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.datasets import prepare_data  # noqa: E402
from src.explainers.gradient import (  # noqa: E402
    gradient_times_input,
    ig_completeness_error,
    integrated_gradients,
    smoothgrad,
)
from src.metrics.faithfulness import fid_curves, fid_summary, total_effect  # noqa: E402
from src.models.tab_resnet import load_checkpoint  # noqa: E402
from src.surrogates.store import list_points, load_surrogate_for  # noqa: E402
from src.utils.repro import (  # noqa: E402
    PROJECT_ROOT,
    config_hash,
    environment_info,
    load_config,
    write_json,
    write_yaml,
)


def compute_explainers(model, x0: np.ndarray, cfg: dict, point_seed: int) -> dict[str, np.ndarray]:
    """Compute the configured gradient explainers for ``model`` at ``x0``."""
    out = {}
    for exp in cfg["explainers"]:
        if exp == "ig":
            out[exp] = integrated_gradients(model, x0, steps=cfg["ig_steps"])
        elif exp == "smoothgrad":
            out[exp] = smoothgrad(model, x0, n=cfg["smoothgrad_n"], sigma=cfg["smoothgrad_sigma"], seed=point_seed)
        elif exp == "smoothgrad_x_input":
            out[exp] = smoothgrad(
                model, x0, n=cfg["smoothgrad_n"], sigma=cfg["smoothgrad_sigma"], times_input=True, seed=point_seed
            )
        elif exp == "grad_x_input":
            out[exp] = gradient_times_input(model, x0)
        else:
            raise ValueError(f"Unknown explainer {exp!r}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    out = PROJECT_ROOT / "runs" / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    write_yaml(cfg, out / "config.yaml")
    write_json(environment_info() | {"config_hash": config_hash(cfg)}, out / "environment.json")

    batt = np.load(PROJECT_ROOT / "runs" / cfg["baselines_run"] / "attributions.npz")
    sroot = PROJECT_ROOT / cfg["surrogates_root"]
    variants = cfg["variants"]
    explainers = cfg["explainers"]

    rows, store = [], {}
    for ds, run in cfg["targets"].items():
        model, ck = load_checkpoint(PROJECT_ROOT / "runs" / run / f"seed_{cfg['checkpoint_seed']}" / "model.pt")
        tcfg = load_config(PROJECT_ROOT / "runs" / run / "config.yaml")["data"]
        data = prepare_data(
            tcfg["name"],
            split_seed=tcfg["split_seed"],
            val_frac=tcfg["val_frac"],
            test_frac=tcfg["test_frac"],
            log1p=tcfg.get("log1p", False),
            max_samples=tcfg.get("max_samples"),
        )
        assert np.array_equal(ck["idx_test"], data.idx_test), f"{ds}: split mismatch"

        pts = batt[f"{ds}/points"]
        for v in variants:
            saved_pts = list_points(ds, v, cfg["checkpoint_seed"], cfg["sigma"], root=sroot)
            assert saved_pts == pts.tolist(), f"{ds}/{v}: saved surrogate points do not match baselines"

        store[f"{ds}/points"] = pts
        attrs_ds: dict[str, list[np.ndarray]] = {}
        t0 = time.time()

        for i, pi in enumerate(pts):
            pi_int = int(pi)
            x0 = data.X_test[pi_int]
            te_target = total_effect(model, x0)
            target_ig = batt[f"{ds}/ig"][i]

            for v in variants:
                g, sck = load_surrogate_for(ds, pi_int, v, cfg["checkpoint_seed"], cfg["sigma"], root=sroot)
                assert np.allclose(sck["x0"], x0, atol=1e-5), f"{ds}/{v}/pt{pi_int}: x0 mismatch"
                te_surr = total_effect(g, x0)
                att = compute_explainers(g, x0, cfg, pi_int)
                comp_err = ig_completeness_error(g, x0, att["ig"]) if "ig" in att else float("nan")

                for exp, a in att.items():
                    method = f"{v}_{exp}"
                    fp, fm = fid_curves(model, x0, a)
                    target_same = batt[f"{ds}/{exp}"][i]
                    rows.append(
                        {
                            "dataset": ds,
                            "point": pi_int,
                            "variant": v,
                            "explainer": exp,
                            "method": method,
                            "total_effect": te_target,
                            "surrogate_total_effect": te_surr,
                            "total_effect_abs_err": abs(te_surr - te_target),
                            "ig_completeness_error": comp_err,
                            "spearman_vs_target_ig": float(spearmanr(np.abs(a), np.abs(target_ig)).statistic),
                            "spearman_vs_direct": float(spearmanr(np.abs(a), np.abs(target_same)).statistic),
                            **fid_summary(fp, fm, te_target),
                        }
                    )
                    attrs_ds.setdefault(method, []).append(a)

        for method, lst in attrs_ds.items():
            store[f"{ds}/{method}"] = np.stack(lst)
        print(f"[{ds}] {len(pts)} points x {len(variants)} variants in {time.time() - t0:.1f}s", flush=True)

    np.savez(out / "attributions.npz", **store)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_point.csv", index=False)

    order = list(cfg["targets"])
    meth_order = [f"{v}_{e}" for v in variants for e in explainers]
    summ = (
        df.groupby(["dataset", "variant", "explainer", "method"])
        .agg(
            n=("point", "size"),
            fid_plus_raw=("fid_plus_auc", "mean"),
            fid_minus_raw=("fid_minus_auc", "mean"),
            fid_plus_raw_med=("fid_plus_auc", "median"),
            fid_minus_raw_med=("fid_minus_auc", "median"),
            spearman_vs_target_ig=("spearman_vs_target_ig", "mean"),
            spearman_vs_direct=("spearman_vs_direct", "mean"),
            ig_completeness_max=("ig_completeness_error", "max"),
            te_abs_err_mean=("total_effect_abs_err", "mean"),
        )
        .reset_index()
    )
    summ["dataset"] = pd.Categorical(summ["dataset"], order, ordered=True)
    summ["method"] = pd.Categorical(summ["method"], meth_order, ordered=True)
    summ = summ.sort_values(["dataset", "method"]).reset_index(drop=True)
    summ.to_csv(out / "summary.csv", index=False)

    md = [
        f"# {cfg['run_name']}",
        "",
        f"config hash `{config_hash(cfg)}` · checkpoint seed {cfg['checkpoint_seed']} · sigma {cfg['sigma']} · x' = 0 (training mean)",
        "",
        "| dataset | method | n | fid+ mean | fid+ median | fid- mean | fid- median | Spearman vs target IG | Spearman vs direct | max IG comp err | mean |Δ total effect| |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in summ.iterrows():
        md.append(
            f"| {r.dataset} | {r.method} | {r.n} | {r.fid_plus_raw:.3f} | {r.fid_plus_raw_med:.3f} | "
            f"{r.fid_minus_raw:.3f} | {r.fid_minus_raw_med:.3f} | {r.spearman_vs_target_ig:.3f} | "
            f"{r.spearman_vs_direct:.3f} | {r.ig_completeness_max:.5f} | {r.te_abs_err_mean:.3f} |"
        )
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("Wrote", out / "summary.md")


if __name__ == "__main__":
    main()
