"""Evaluate V0 and V1 surrogate explainers across all 3 ResNet seeds (0, 1, 2) on MAGIC & Covertype.

Reads:
  runs/baselines/ (seed 0), runs/baselines_seed1/ (seed 1), runs/baselines_seed2/ (seed 2)
  artifacts/surrogates/<ds>/ck{0,1,2}/sigma0.5/{v0,v1}/

Writes:
  runs/surrogate_explainers_multiseed/per_point.csv
  report/tables/multiseed_faithfulness.{csv,md}
  report/tables/multiseed_paired.{csv,md}
  report/figures/option2_fig1_multiseed.png

Usage:
    .venv/bin/python scripts/run_multiseed_explainers.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.datasets import prepare_data  # noqa: E402
from src.explainers.gradient import integrated_gradients, smoothgrad  # noqa: E402
from src.metrics.explanation_metrics import bootstrap_ci, holm_adjust, input_free_spearman, mask_infidelity  # noqa: E402
from src.metrics.faithfulness import fid_curves, fid_summary, total_effect  # noqa: E402
from src.models.tab_resnet import load_checkpoint  # noqa: E402
from src.surrogates.store import list_points, load_surrogate_for  # noqa: E402
from src.utils.repro import PROJECT_ROOT, load_config  # noqa: E402

TAB = PROJECT_ROOT / "report" / "tables"
FIG = PROJECT_ROOT / "report" / "figures"
DS_MAP = {"magic": ("MAGIC", "target_magic_resnet"), "covtype_binary": ("Covertype", "target_covtype_binary_resnet")}
SEED_BASE = {0: "baselines", 1: "baselines_seed1", 2: "baselines_seed2"}
RNG = np.random.default_rng(12345)


@torch.no_grad()
def fvals(model, X: np.ndarray) -> np.ndarray:
    return model(torch.as_tensor(np.atleast_2d(X), dtype=torch.float32)).numpy().astype(np.float64)


def safe_wilcoxon(diff: np.ndarray) -> float:
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        return float(wilcoxon(diff).pvalue)
    except ValueError:
        return 1.0


def fmt_ci(m, lo, hi, nd=2):
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def save_table(df: pd.DataFrame, name: str, floatfmt: str = "%.3f", note: str = "") -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    cols = list(df.columns)
    lines = [note, ""] if note else []
    lines.extend(["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"])
    for _, r in df.iterrows():
        cells = [
            ("n/a" if np.isnan(v) else floatfmt % v) if isinstance(v, (float, np.floating)) and not isinstance(v, bool) else str(v)
            for v in r
        ]
        lines.append("| " + " | ".join(cells) + " |")
    (TAB / f"{name}.md").write_text("\n".join(lines) + "\n")


def main():
    out_dir = PROJECT_ROOT / "runs" / "surrogate_explainers_multiseed"
    out_dir.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    rows = []
    for ds, (ds_label, target_run) in DS_MAP.items():
        tcfg = load_config(PROJECT_ROOT / "runs" / target_run / "config.yaml")["data"]
        data = prepare_data(
            tcfg["name"],
            split_seed=tcfg["split_seed"],
            val_frac=tcfg["val_frac"],
            test_frac=tcfg["test_frac"],
            log1p=tcfg.get("log1p", False),
            max_samples=tcfg.get("max_samples"),
        )
        for seed in (0, 1, 2):
            model, ck = load_checkpoint(PROJECT_ROOT / "runs" / target_run / f"seed_{seed}" / "model.pt")
            assert np.array_equal(ck["idx_test"], data.idx_test)
            batt = np.load(PROJECT_ROOT / "runs" / SEED_BASE[seed] / "attributions.npz")
            pts = batt[f"{ds}/points"]
            for v in ("v0", "v1"):
                assert list_points(ds, v, ckpt_seed=seed, sigma=0.5) == pts.tolist(), (ds, seed, v)

            for i, pi in enumerate(pts):
                pi_int = int(pi)
                x0 = data.X_test[pi_int]
                d = len(x0)
                te = total_effect(model, x0)
                f0 = float(fvals(model, x0)[0])
                rng_m = np.random.default_rng([0, pi_int, 7])
                masks = rng_m.random((256, d)) < 0.5
                f_masked = fvals(model, np.where(masks, 0.0, x0))
                a_tig = batt[f"{ds}/ig"][i]

                methods = {
                    "ig": a_tig,
                    "lime_linear@0.5": batt[f"{ds}/lime_linear@0.5"][i],
                    "smoothgrad_x_input": batt[f"{ds}/smoothgrad_x_input"][i],
                }
                for v in ("v0", "v1"):
                    g, _ = load_surrogate_for(ds, pi_int, v, ckpt_seed=seed, sigma=0.5)
                    methods[f"{v}_ig"] = integrated_gradients(g, x0, steps=100)
                    methods[f"{v}_smoothgrad_x_input"] = smoothgrad(g, x0, n=100, sigma=0.25, times_input=True, seed=pi_int)

                for mname, a in methods.items():
                    fp, fm = fid_curves(model, x0, a)
                    fs = fid_summary(fp, fm, te)
                    inf = mask_infidelity(f0, f_masked, masks, a)
                    sp_free = 1.0 if mname == "ig" else input_free_spearman(a, a_tig, x0)
                    top5 = np.argsort(-np.abs(a_tig), kind="stable")[:5]
                    sign5 = 1.0 if mname == "ig" else float(np.mean(np.sign(a[top5]) == np.sign(a_tig[top5])))
                    rows.append(
                        {
                            "dataset": ds,
                            "dataset_label": ds_label,
                            "seed": seed,
                            "point": pi_int,
                            "method": mname,
                            "fid_plus_auc": fs["fid_plus_auc"],
                            "fid_minus_auc": fs["fid_minus_auc"],
                            "infidelity": inf["infidelity"],
                            "infidelity_opt": inf["infidelity_opt"],
                            "input_free_vs_ig": sp_free,
                            "sign_top5": sign5,
                        }
                    )
            print(f"[multiseed] {ds} seed {seed} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_point.csv", index=False)

    # Table 1: per-seed & pooled summary
    m_order = ["ig", "lime_linear@0.5", "v0_ig", "v1_ig", "v1_smoothgrad_x_input"]
    m_labels = {
        "ig": "Direct IG",
        "lime_linear@0.5": "LIME-linear σ=0.5",
        "v0_ig": "V0 IG",
        "v1_ig": "V1 IG",
        "v1_smoothgrad_x_input": "V1 SG×in",
    }
    summ_rows = []
    for ds in ("magic", "covtype_binary"):
        for scope, sub_ds in [("pooled (3 seeds)", df[df.dataset == ds])] + [
            (f"seed {s}", df[(df.dataset == ds) & (df.seed == s)]) for s in (0, 1, 2)
        ]:
            for m in m_order:
                sub = sub_ds[sub_ds.method == m]
                summ_rows.append(
                    {
                        "dataset": DS_MAP[ds][0],
                        "scope": scope,
                        "method": m_labels[m],
                        "n": len(sub),
                        "fid+ mean [95% CI]": fmt_ci(*bootstrap_ci(sub.fid_plus_auc.values, rng=RNG)),
                        "fid- mean [95% CI]": fmt_ci(*bootstrap_ci(sub.fid_minus_auc.values, rng=RNG)),
                        "infidelity mean [95% CI]": fmt_ci(*bootstrap_ci(sub.infidelity.values, rng=RNG)),
                        "input-free Spearman vs IG": fmt_ci(*bootstrap_ci(sub.input_free_vs_ig.values, rng=RNG)),
                        "sign agree (IG top-5)": fmt_ci(*bootstrap_ci(sub.sign_top5.values, rng=RNG)),
                    }
                )
    save_table(pd.DataFrame(summ_rows), "multiseed_faithfulness", "%.2f")

    # Table 2: Paired comparisons per seed and pooled across all 3 seeds
    comps = [
        ("V1 IG vs LIME-linear (σ=0.5)", "v1_ig", "lime_linear@0.5"),
        ("V1 IG vs V0 IG", "v1_ig", "v0_ig"),
        ("V1 IG vs Direct IG", "v1_ig", "ig"),
        ("V0 IG vs LIME-linear (σ=0.5)", "v0_ig", "lime_linear@0.5"),
    ]
    paired_rows = []
    for ds in ("magic", "covtype_binary"):
        for scope, sub_ds in [("pooled (3 seeds, n=300)", df[df.dataset == ds])] + [
            (f"seed {s} (n=100)", df[(df.dataset == ds) & (df.seed == s)]) for s in (0, 1, 2)
        ]:
            for metric, mlabel, better in (
                ("fid_plus_auc", "fid+", "higher"),
                ("fid_minus_auc", "fid-", "lower"),
                ("infidelity", "infidelity", "lower"),
                ("input_free_vs_ig", "input-free Spearman", "higher"),
            ):
                ps, recs = [], []
                for clab, ma, mb in comps:
                    va = sub_ds[sub_ds.method == ma].sort_values(["seed", "point"])[metric].to_numpy()
                    vb = sub_ds[sub_ds.method == mb].sort_values(["seed", "point"])[metric].to_numpy()
                    ok = (~np.isnan(va)) & (~np.isnan(vb))
                    diff = va[ok] - vb[ok]
                    p = safe_wilcoxon(diff)
                    ps.append(p)
                    win = float(np.mean(diff > 0) if better == "higher" else np.mean(diff < 0))
                    recs.append(
                        {
                            "dataset": DS_MAP[ds][0],
                            "scope": scope,
                            "metric": mlabel,
                            "comparison (A - B)": clab,
                            "mean diff [95% CI]": fmt_ci(*bootstrap_ci(diff, rng=RNG), 3),
                            "A better rate": f"{win:.0%}",
                            "p (Wilcoxon)": p,
                        }
                    )
                for r_, pa in zip(recs, holm_adjust(ps)):
                    r_["p (Holm)"] = float(pa)
                    paired_rows.append(r_)
    save_table(pd.DataFrame(paired_rows), "multiseed_paired", "%.3g")

    # Figure 1: Per-seed replication (fid-, infidelity, input-free Spearman)
    fig, ax = plt.subplots(2, 3, figsize=(16, 7.5))
    plot_methods = ["ig", "lime_linear@0.5", "v0_ig", "v1_ig"]
    cols = {"ig": "#1f77b4", "lime_linear@0.5": "#d62728", "v0_ig": "#4c78a8", "v1_ig": "#f58518"}
    for row_i, ds in enumerate(("magic", "covtype_binary")):
        for col_i, (metric, ylabel) in enumerate(
            (("fid_minus_auc", "fid- (lower = better)"), ("infidelity", "Mask infidelity (lower = better)"), ("input_free_vs_ig", "Input-free Spearman vs Direct IG"))
        ):
            x = np.arange(3)
            w = 0.19
            for k_, m in enumerate(plot_methods):
                means, errs_lo, errs_hi = [], [], []
                for s in (0, 1, 2):
                    vals = df[(df.dataset == ds) & (df.seed == s) & (df.method == m)][metric].values
                    mu, lo, hi = bootstrap_ci(vals, rng=RNG)
                    means.append(mu)
                    errs_lo.append(mu - lo)
                    errs_hi.append(hi - mu)
                ax[row_i, col_i].bar(x + (k_ - 1.5) * w, means, width=w, color=cols[m], label=m_labels[m], yerr=[errs_lo, errs_hi], capsize=2.5)
            ax[row_i, col_i].set_xticks(x)
            ax[row_i, col_i].set_xticklabels(["Seed 0", "Seed 1", "Seed 2"])
            ax[row_i, col_i].set_ylabel(ylabel)
            ax[row_i, col_i].set_title(f"{DS_MAP[ds][0]}: {metric.replace('_', ' ')}")
            ax[row_i, col_i].grid(axis="y", alpha=0.3)
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("Multi-seed Replication Across Independently Trained ResNets (Seeds 0, 1, 2; n=100 per seed)")
    fig.tight_layout()
    fig.savefig(FIG / "option2_fig1_multiseed.png", dpi=150)
    plt.close(fig)
    print("Finished multiseed analysis!")


if __name__ == "__main__":
    main()
