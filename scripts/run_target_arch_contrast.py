"""Compare GELU ResNet vs ReLU ResNet vs Small Plain MLP targets (40 pts each on MAGIC & Covertype).

Tests:
  1) On a piecewise-linear ReLU ResNet (noisy gradients), can a smooth SiLU V1/V0 surrogate beat Direct IG?
  2) On a small plain MLP target, does LIME-linear fit much better (RQ3 target-complexity scaling)?

Usage:
    .venv/bin/python scripts/run_target_arch_contrast.py
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
from src.metrics.explanation_metrics import bootstrap_ci, input_free_spearman, mask_infidelity  # noqa: E402
from src.metrics.faithfulness import fid_curves, fid_summary, total_effect  # noqa: E402
from src.models.tab_resnet import load_checkpoint  # noqa: E402
from src.neighborhoods import sample_neighborhood, teacher_signals  # noqa: E402
from src.surrogates.linear import fit_linear_surrogate  # noqa: E402
from src.surrogates.mlp import LinearTorch, SurrogateConfig, fidelity_metrics, train_surrogate  # noqa: E402
from src.surrogates.store import load_surrogate_for  # noqa: E402
from src.utils.repro import PROJECT_ROOT, load_config  # noqa: E402

TAB = PROJECT_ROOT / "report" / "tables"
FIG = PROJECT_ROOT / "report" / "figures"
RNG = np.random.default_rng(12345)

ARCHS = {
    "magic": [
        ("GELU ResNet", "target_magic_resnet", True),
        ("ReLU ResNet", "target_magic_relu_resnet", False),
        ("Small MLP", "target_magic_small_mlp", False),
    ],
    "covtype_binary": [
        ("GELU ResNet", "target_covtype_binary_resnet", True),
        ("ReLU ResNet", "target_covtype_relu_resnet", False),
        ("Small MLP", "target_covtype_small_mlp", False),
    ],
}


@torch.no_grad()
def fvals(model, X: np.ndarray) -> np.ndarray:
    return model(torch.as_tensor(np.atleast_2d(X), dtype=torch.float32)).numpy().astype(np.float64)


def run_one_point(task: dict) -> list[dict]:
    torch.set_num_threads(1)
    ds, arch_label, target_run, use_saved = task["ds"], task["arch"], task["run"], task["use_saved"]
    pi = int(task["point"])
    model, ck = load_checkpoint(PROJECT_ROOT / "runs" / target_run / "seed_0" / "model.pt")
    tcfg = load_config(PROJECT_ROOT / "runs" / target_run / "config.yaml")["data"]
    data = prepare_data(
        tcfg["name"], split_seed=tcfg["split_seed"], val_frac=tcfg["val_frac"],
        test_frac=tcfg["test_frac"], log1p=tcfg.get("log1p", False), max_samples=tcfg.get("max_samples"),
    )
    x0 = data.X_test[pi]
    d = len(x0)

    rng = np.random.default_rng([0, pi, 500])
    Z = sample_neighborhood(x0, 0.5, 4000 + 1000 + 5000, rng)
    f, G = teacher_signals(model, Z)
    Ztr, ftr, Gtr = Z[:4000], f[:4000], G[:4000]
    Zva, fva, Gva = Z[4000:5000], f[4000:5000], G[4000:5000]
    Zev, fev, Gev = Z[5000:], f[5000:], G[5000:]
    Zp = np.linspace(1.0 / 50.0, 1.0, 50)[:, None] * x0[None, :]
    fp, Gp = teacher_signals(model, Zp)
    f0_t, G0_t = teacher_signals(model, x0[None, :])

    lin = fit_linear_surrogate(Z[:5000], f[:5000], x0, alpha=1e-3)
    lin_m = fidelity_metrics(LinearTorch(lin.w, lin.b), x0, float(f0_t[0]), G0_t[0], Zev, fev, Gev, Zp, fp, Gp)

    v0_yaml = load_config(PROJECT_ROOT / "configs" / "surrogate_v0.yaml")["surrogate"]
    v1_yaml = load_config(PROJECT_ROOT / "configs" / "surrogate_v1.yaml")["surrogate"]
    v0_cfg = SurrogateConfig(**{k: v for k, v in v0_yaml.items() if k in SurrogateConfig.__dataclass_fields__})
    v1_cfg = SurrogateConfig(**{k: v for k, v in v1_yaml.items() if k in SurrogateConfig.__dataclass_fields__})
    assert v0_cfg.variant == "v0" and v1_cfg.variant == "v1" and v1_cfg.lam == 10.0

    if use_saved:
        g_v0, _ = load_surrogate_for(ds, pi, "v0")
        g_v1, _ = load_surrogate_for(ds, pi, "v1")
    else:
        g_v0, _ = train_surrogate(v0_cfg, x0, 0.5, Ztr, ftr, Gtr, Zva, fva, Gva, seed=pi)
        g_v1, _ = train_surrogate(v1_cfg, x0, 0.5, Ztr, ftr, Gtr, Zva, fva, Gva, seed=pi)

    v0_m = fidelity_metrics(g_v0, x0, float(f0_t[0]), G0_t[0], Zev, fev, Gev, Zp, fp, Gp)
    v1_m = fidelity_metrics(g_v1, x0, float(f0_t[0]), G0_t[0], Zev, fev, Gev, Zp, fp, Gp)

    # Explainers
    a_tig = integrated_gradients(model, x0, steps=100)
    a_tsg = smoothgrad(model, x0, n=100, sigma=0.25, times_input=True, seed=pi)
    a_lin = lin.w * x0
    a_v0ig = integrated_gradients(g_v0, x0, steps=100)
    a_v1ig = integrated_gradients(g_v1, x0, steps=100)
    a_v1sg = smoothgrad(g_v1, x0, n=100, sigma=0.25, times_input=True, seed=pi)

    te = total_effect(model, x0)
    rng_m = np.random.default_rng([0, pi, 7])
    masks = rng_m.random((256, d)) < 0.5
    f0 = float(fvals(model, x0)[0])
    f_masked = fvals(model, np.where(masks, 0.0, x0))

    method_map = {
        "Direct IG": (a_tig, np.nan, np.nan),
        "Direct SG×in": (a_tsg, np.nan, np.nan),
        "LIME-linear σ=0.5": (a_lin, lin_m["r2"], lin_m["gcos"]),
        "V0 IG": (a_v0ig, v0_m["r2"], v0_m["gcos"]),
        "V1 IG": (a_v1ig, v1_m["r2"], v1_m["gcos"]),
        "V1 SG×in": (a_v1sg, v1_m["r2"], v1_m["gcos"]),
    }

    out = []
    for mname, (a, r2_val, gcos_val) in method_map.items():
        fp_, fm_ = fid_curves(model, x0, a)
        fs = fid_summary(fp_, fm_, te)
        inf = mask_infidelity(f0, f_masked, masks, a)
        out.append(
            {
                "dataset": ds,
                "arch": arch_label,
                "point": pi,
                "method": mname,
                "r2": r2_val,
                "gcos": gcos_val,
                "fid_plus": fs["fid_plus_auc"],
                "fid_minus": fs["fid_minus_auc"],
                "infidelity": inf["infidelity"],
                "infidelity_opt": inf["infidelity_opt"],
                "input_free_vs_ig": 1.0 if mname == "Direct IG" else input_free_spearman(a, a_tig, x0),
            }
        )
    return out


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    batt = np.load(PROJECT_ROOT / "runs" / "baselines" / "attributions.npz")
    tasks = []
    for ds in ("magic", "covtype_binary"):
        pts = batt[f"{ds}/points"][:40]
        for arch_label, run_name, use_saved in ARCHS[ds]:
            for pi in pts:
                tasks.append({"ds": ds, "arch": arch_label, "run": run_name, "use_saved": use_saved, "point": int(pi)})

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, r in enumerate(ex.map(run_one_point, tasks, chunksize=1)):
            rows.extend(r)
            if (i + 1) % 40 == 0 or i + 1 == len(tasks):
                print(f"[arch_contrast] {i + 1}/{len(tasks)} tasks in {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(TAB / "target_arch_contrast_raw.csv", index=False)

    ds_name = {"magic": "MAGIC", "covtype_binary": "Covertype"}
    summ_rows = []
    for ds in ("magic", "covtype_binary"):
        for arch_label, _, _ in ARCHS[ds]:
            for m in ("Direct IG", "Direct SG×in", "LIME-linear σ=0.5", "V0 IG", "V1 IG", "V1 SG×in"):
                sub = df[(df.dataset == ds) & (df.arch == arch_label) & (df.method == m)]
                summ_rows.append(
                    {
                        "dataset": ds_name[ds],
                        "target": arch_label,
                        "method": m,
                        "R^2": f"{sub.r2.mean():.3f}" if not sub.r2.isna().all() else "—",
                        "gcos": f"{sub.gcos.mean():.3f}" if not sub.gcos.isna().all() else "—",
                        "fid+ mean": float(sub.fid_plus.mean()),
                        "fid- mean": float(sub.fid_minus.mean()),
                        "infidelity mean": float(sub.infidelity.mean()),
                        "input-free vs IG": float(sub.input_free_vs_ig.mean()),
                    }
                )
    sdf = pd.DataFrame(summ_rows)
    sdf.to_csv(TAB / "target_arch_contrast.csv", index=False)
    (TAB / "target_arch_contrast.md").write_text(
        "| " + " | ".join(sdf.columns) + " |\n|" + "|".join("---" for _ in sdf.columns) + "|\n"
        + "\n".join("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |" for _, r in sdf.iterrows()) + "\n"
    )

    # Paired V1 IG vs Direct IG & V1 IG vs LIME-linear on each architecture
    p_rows = []
    for ds in ("magic", "covtype_binary"):
        for arch_label, _, _ in ARCHS[ds]:
            sub = df[(df.dataset == ds) & (df.arch == arch_label)]
            for clab, ma, mb in (("V1 IG vs Direct IG", "V1 IG", "Direct IG"), ("V1 IG vs LIME-linear", "V1 IG", "LIME-linear σ=0.5")):
                for metric in ("fid_minus", "infidelity"):
                    va = sub[sub.method == ma].sort_values("point")[metric].to_numpy()
                    vb = sub[sub.method == mb].sort_values("point")[metric].to_numpy()
                    diff = va - vb
                    m_, lo, hi = bootstrap_ci(diff, rng=RNG)
                    p_rows.append(
                        {
                            "dataset": ds_name[ds],
                            "target": arch_label,
                            "comparison": clab,
                            "metric": metric,
                            "mean diff [95% CI]": f"{m_:.3f} [{lo:.3f}, {hi:.3f}]",
                            "p (Wilcoxon)": float(wilcoxon(diff).pvalue),
                        }
                    )
    pdf = pd.DataFrame(p_rows)
    pdf.to_csv(TAB / "target_arch_paired.csv", index=False)
    (TAB / "target_arch_paired.md").write_text(
        "| " + " | ".join(pdf.columns) + " |\n|" + "|".join("---" for _ in pdf.columns) + "|\n"
        + "\n".join("| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in r) + " |" for _, r in pdf.iterrows()) + "\n"
    )

    # Figure 2: Architecture contrast
    fig, ax = plt.subplots(2, 3, figsize=(16, 7.2))
    archs = ["GELU ResNet", "ReLU ResNet", "Small MLP"]
    xpos = np.arange(len(archs))
    w = 0.22
    for row_i, ds in enumerate(("magic", "covtype_binary")):
        # Col 0: Linear surrogate R2 & gcos (RQ3 target complexity check)
        r2_lin = [df[(df.dataset == ds) & (df.arch == a) & (df.method == "LIME-linear σ=0.5")].r2.mean() for a in archs]
        g_lin = [df[(df.dataset == ds) & (df.arch == a) & (df.method == "LIME-linear σ=0.5")].gcos.mean() for a in archs]
        g_v1 = [df[(df.dataset == ds) & (df.arch == a) & (df.method == "V1 IG")].gcos.mean() for a in archs]
        ax[row_i, 0].bar(xpos - w, r2_lin, width=w, color="#8c8c8c", label="LIME-linear R²")
        ax[row_i, 0].bar(xpos, g_lin, width=w, color="#d62728", label="LIME-linear gcos")
        ax[row_i, 0].bar(xpos + w, g_v1, width=w, color="#f58518", label="V1 gcos")
        ax[row_i, 0].set_ylim(0, 1.08)
        ax[row_i, 0].set_title(f"{ds_name[ds]}: Surrogate fit by target")

        for col_i, (metric, ylabel) in enumerate((("fid_minus", "fid- (lower = better)"), ("infidelity", "Infidelity (lower = better)")), start=1):
            for k_, (m, col) in enumerate((("Direct IG", "#1f77b4"), ("LIME-linear σ=0.5", "#d62728"), ("V0 IG", "#4c78a8"), ("V1 IG", "#f58518"))):
                vals = [df[(df.dataset == ds) & (df.arch == a) & (df.method == m)][metric].mean() for a in archs]
                ax[row_i, col_i].bar(xpos + (k_ - 1.5) * 0.19, vals, width=0.19, color=col, label=m)
            ax[row_i, col_i].set_ylabel(ylabel)
            ax[row_i, col_i].set_title(f"{ds_name[ds]}: {metric.replace('_', ' ')}")
        for col_i in range(3):
            ax[row_i, col_i].set_xticks(xpos)
            ax[row_i, col_i].set_xticklabels(archs)
            ax[row_i, col_i].grid(axis="y", alpha=0.3)
    ax[0, 0].legend(fontsize=7.5)
    ax[0, 1].legend(fontsize=7.5)
    fig.suptitle("Target Architecture Contrast: GELU ResNet vs ReLU ResNet vs Small Plain MLP (40 pts each)")
    fig.tight_layout()
    fig.savefig(FIG / "option2_fig2_arch_contrast.png", dpi=150)
    plt.close(fig)
    print("Finished target architecture contrast!")


if __name__ == "__main__":
    main()
