"""Neighborhood sigma & surrogate size ablation on downstream explanations + lime package cross-check.

Part A (40 pts each on MAGIC & Covertype, seed-0 ResNet):
  Compares sigma in {0.25, 0.5, 1.0} for V1 and LIME-linear, plus Small V1 (depth=2, width=64) at sigma=0.5.
Part B (25 pts per dataset across all 4 datasets, seed-0 ResNet):
  Cross-checks our LIME-linear (uniform ridge) against exponential-kernel weighted ridge AND the
  official `lime` package (`LimeTabularExplainer`).

Usage:
    .venv/bin/python scripts/run_sigma_size_and_lime.py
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
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.datasets import prepare_data  # noqa: E402
from src.explainers.gradient import integrated_gradients  # noqa: E402
from src.metrics.explanation_metrics import input_free_spearman, mask_infidelity  # noqa: E402
from src.metrics.faithfulness import fid_curves, fid_summary, total_effect  # noqa: E402
from src.models.tab_resnet import load_checkpoint  # noqa: E402
from src.neighborhoods import sample_neighborhood, teacher_signals  # noqa: E402
from src.surrogates.linear import fit_linear_surrogate  # noqa: E402
from src.surrogates.mlp import LinearTorch, SurrogateConfig, fidelity_metrics, train_surrogate  # noqa: E402
from src.surrogates.store import load_surrogate_for  # noqa: E402
from src.utils.repro import PROJECT_ROOT, load_config  # noqa: E402

TAB = PROJECT_ROOT / "report" / "tables"
FIG = PROJECT_ROOT / "report" / "figures"
DS_RUNS = {
    "breast_cancer": ("Breast Cancer", "target_breast_cancer_resnet"),
    "spambase": ("Spambase", "target_spambase_resnet"),
    "magic": ("MAGIC", "target_magic_resnet"),
    "covtype_binary": ("Covertype", "target_covtype_binary_resnet"),
}


@torch.no_grad()
def fvals(model, X: np.ndarray) -> np.ndarray:
    return model(torch.as_tensor(np.atleast_2d(X), dtype=torch.float32)).numpy().astype(np.float64)


def run_ablation_point(task: dict) -> list[dict]:
    torch.set_num_threads(1)
    ds, pi = task["ds"], int(task["point"])
    model, _ = load_checkpoint(PROJECT_ROOT / "runs" / DS_RUNS[ds][1] / "seed_0" / "model.pt")
    tcfg = load_config(PROJECT_ROOT / "runs" / DS_RUNS[ds][1] / "config.yaml")["data"]
    data = prepare_data(
        tcfg["name"], split_seed=tcfg["split_seed"], val_frac=tcfg["val_frac"],
        test_frac=tcfg["test_frac"], log1p=tcfg.get("log1p", False), max_samples=tcfg.get("max_samples"),
    )
    x0 = data.X_test[pi]
    d = len(x0)
    a_tig = task["target_ig"]
    te = total_effect(model, x0)
    rng_m = np.random.default_rng([0, pi, 7])
    masks = rng_m.random((256, d)) < 0.5
    f0 = float(fvals(model, x0)[0])
    f_masked = fvals(model, np.where(masks, 0.0, x0))

    v1_yaml = load_config(PROJECT_ROOT / "configs" / "surrogate_v1.yaml")["surrogate"]
    v1_base = {k: v for k, v in v1_yaml.items() if k in SurrogateConfig.__dataclass_fields__}
    assert v1_base["variant"] == "v1" and v1_base["lam"] == 10.0 and v1_base["width"] == 128
    Zp = np.linspace(1.0 / 50.0, 1.0, 50)[:, None] * x0[None, :]
    fp, Gp = teacher_signals(model, Zp)
    f0_t, G0_t = teacher_signals(model, x0[None, :])

    out = []
    configs = [
        ("V1 (σ=0.25, d4×w128)", 0.25, v1_base, False),
        ("V1 (σ=0.5, d4×w128)", 0.5, v1_base, True),
        ("V1 (σ=1.0, d4×w128)", 1.0, v1_base, False),
        ("V1-small (σ=0.5, d2×w64)", 0.5, {**v1_base, "depth": 2, "width": 64}, False),
    ]
    for label, sigma, cfg_dict, use_saved in configs:
        rng = np.random.default_rng([0, pi, int(round(sigma * 1000))])
        Z = sample_neighborhood(x0, sigma, 10000, rng)
        f, G = teacher_signals(model, Z)
        Ztr, ftr, Gtr = Z[:4000], f[:4000], G[:4000]
        Zva, fva, Gva = Z[4000:5000], f[4000:5000], G[4000:5000]
        Zev, fev, Gev = Z[5000:], f[5000:], G[5000:]

        if use_saved:
            g, _ = load_surrogate_for(ds, pi, "v1")
        else:
            g, _ = train_surrogate(SurrogateConfig(**cfg_dict), x0, sigma, Ztr, ftr, Gtr, Zva, fva, Gva, seed=pi)
        m = fidelity_metrics(g, x0, float(f0_t[0]), G0_t[0], Zev, fev, Gev, Zp, fp, Gp)
        a = integrated_gradients(g, x0, steps=100)
        fp_, fm_ = fid_curves(model, x0, a)
        fs = fid_summary(fp_, fm_, te)
        inf = mask_infidelity(f0, f_masked, masks, a)
        out.append(
            {
                "dataset": DS_RUNS[ds][0],
                "point": pi,
                "config": label,
                "r2": m["r2"],
                "gcos": m["gcos"],
                "path_gcos": m["path_gcos"],
                "fid_plus": fs["fid_plus_auc"],
                "fid_minus": fs["fid_minus_auc"],
                "infidelity": inf["infidelity"],
                "input_free_vs_ig": input_free_spearman(a, a_tig, x0),
            }
        )

        # Also score LIME-linear at each sigma
        if label.startswith("V1 ("):
            lin = fit_linear_surrogate(Z[:5000], f[:5000], x0, alpha=1e-3)
            lm = fidelity_metrics(LinearTorch(lin.w, lin.b), x0, float(f0_t[0]), G0_t[0], Zev, fev, Gev, Zp, fp, Gp)
            al = lin.w * x0
            fpl, fml = fid_curves(model, x0, al)
            fsl = fid_summary(fpl, fml, te)
            infl = mask_infidelity(f0, f_masked, masks, al)
            out.append(
                {
                    "dataset": DS_RUNS[ds][0],
                    "point": pi,
                    "config": f"LIME-linear (σ={sigma:g})",
                    "r2": lm["r2"],
                    "gcos": lm["gcos"],
                    "path_gcos": lm["path_gcos"],
                    "fid_plus": fsl["fid_plus_auc"],
                    "fid_minus": fsl["fid_minus_auc"],
                    "infidelity": infl["infidelity"],
                    "input_free_vs_ig": input_free_spearman(al, a_tig, x0),
                }
            )
    return out


def run_lime_crosscheck(batt) -> pd.DataFrame:
    rows = []
    for ds, (ds_label, run_name) in DS_RUNS.items():
        model, _ = load_checkpoint(PROJECT_ROOT / "runs" / run_name / "seed_0" / "model.pt")
        tcfg = load_config(PROJECT_ROOT / "runs" / run_name / "config.yaml")["data"]
        data = prepare_data(
            tcfg["name"], split_seed=tcfg["split_seed"], val_frac=tcfg["val_frac"],
            test_frac=tcfg["test_frac"], log1p=tcfg.get("log1p", False), max_samples=tcfg.get("max_samples"),
        )
        # Official LIME tabular explainer predicting positive-class probability (or logit wrapper)
        def predict_prob(X_in):
            p1 = torch.sigmoid(torch.as_tensor(fvals(model, X_in))).numpy()
            return np.column_stack([1.0 - p1, p1])

        explainer = LimeTabularExplainer(
            data.X_train,
            feature_names=data.feature_names,
            mode="classification",
            discretize_continuous=False,
            sample_around_instance=True,
            random_state=0,
        )

        pts = batt[f"{ds}/points"][:25]
        for i, pi in enumerate(pts):
            pi_int = int(pi)
            x0 = data.X_test[pi_int]
            d = len(x0)
            a_tig = batt[f"{ds}/ig"][i]
            a_ours = batt[f"{ds}/lime_linear@0.5"][i]

            # Proximity-weighted LIME (exponential kernel on our same Gaussian neighborhood)
            rng = np.random.default_rng([0, pi_int, 500])
            Z = sample_neighborhood(x0, 0.5, 5000, rng)
            fz, _ = teacher_signals(model, Z)
            kw = 0.75 * np.sqrt(d)
            dists = np.linalg.norm(Z - x0, axis=1)
            weights = np.exp(-(dists ** 2) / (kw ** 2))
            a_weighted = fit_linear_surrogate(Z, fz, x0, sample_weight=weights, alpha=1e-3).w * x0

            # Official lime package (using all d features, 5000 samples)
            exp = explainer.explain_instance(x0, predict_prob, num_features=d, num_samples=5000)
            w_lime = np.zeros(d)
            for feat_idx, weight in exp.local_exp[1]:
                w_lime[feat_idx] = weight
            # Note: official LIME with standardize=True scales perturbations by training std (~1 in standardized space)
            a_pkg = w_lime * x0

            te = total_effect(model, x0)
            rng_m = np.random.default_rng([0, pi_int, 7])
            masks = rng_m.random((256, d)) < 0.5
            f0 = float(fvals(model, x0)[0])
            f_masked = fvals(model, np.where(masks, 0.0, x0))

            for mname, a in (
                ("Ours (uniform ridge, σ=0.5)", a_ours),
                ("Proximity-weighted ridge (σ=0.5)", a_weighted),
                ("Official lime package (prob)", a_pkg),
                ("Official lime weights direct", w_lime),
            ):
                fp, fm = fid_curves(model, x0, a)
                fs = fid_summary(fp, fm, te)
                inf = mask_infidelity(f0, f_masked, masks, a)
                rows.append(
                    {
                        "dataset": ds_label,
                        "point": pi_int,
                        "method": mname,
                        "fid_plus": fs["fid_plus_auc"],
                        "fid_minus": fs["fid_minus_auc"],
                        "infidelity": inf["infidelity"],
                        "spearman_vs_ours": float(spearmanr(np.abs(a), np.abs(a_ours)).statistic),
                        "spearman_vs_ig": float(spearmanr(np.abs(a), np.abs(a_tig)).statistic),
                    }
                )
    return pd.DataFrame(rows)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    batt = np.load(PROJECT_ROOT / "runs" / "baselines" / "attributions.npz")

    tasks = []
    for ds in ("magic", "covtype_binary"):
        pts = batt[f"{ds}/points"][:40]
        igs = batt[f"{ds}/ig"][:40]
        for pi, a_ig in zip(pts, igs):
            tasks.append({"ds": ds, "point": int(pi), "target_ig": a_ig})

    t0 = time.time()
    ab_rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, r in enumerate(ex.map(run_ablation_point, tasks, chunksize=1)):
            ab_rows.extend(r)
            if (i + 1) % 20 == 0 or i + 1 == len(tasks):
                print(f"[sigma_size] {i + 1}/{len(tasks)} tasks in {time.time() - t0:.0f}s", flush=True)

    ab = pd.DataFrame(ab_rows)
    ab_summ = ab.groupby(["dataset", "config"], sort=False)[
        ["r2", "gcos", "path_gcos", "fid_plus", "fid_minus", "infidelity", "input_free_vs_ig"]
    ].mean().reset_index()
    ab_summ.to_csv(TAB / "sigma_size_ablation.csv", index=False)
    (TAB / "sigma_size_ablation.md").write_text(
        "| " + " | ".join(ab_summ.columns) + " |\n|" + "|".join("---" for _ in ab_summ.columns) + "|\n"
        + "\n".join("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |" for _, r in ab_summ.iterrows()) + "\n"
    )

    lime_df = run_lime_crosscheck(batt)
    lime_summ = lime_df.groupby(["dataset", "method"], sort=False)[
        ["fid_plus", "fid_minus", "infidelity", "spearman_vs_ours", "spearman_vs_ig"]
    ].mean().reset_index()
    lime_summ.to_csv(TAB / "lime_crosscheck.csv", index=False)
    (TAB / "lime_crosscheck.md").write_text(
        "| " + " | ".join(lime_summ.columns) + " |\n|" + "|".join("---" for _ in lime_summ.columns) + "|\n"
        + "\n".join("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |" for _, r in lime_summ.iterrows()) + "\n"
    )

    # Figure 3: Sigma & size ablation on MAGIC and Covertype
    fig, ax = plt.subplots(2, 3, figsize=(16, 7.2))
    sigmas = [0.25, 0.5, 1.0]
    for row_i, ds_lab in enumerate(("MAGIC", "Covertype")):
        sub = ab_summ[ab_summ.dataset == ds_lab]
        v1_sig = [sub[sub.config.isin([f"V1 (σ={s}, d4×w128)", f"V1 (σ={s:g}, d4×w128)"])].iloc[0] for s in sigmas]
        lin_sig = [sub[sub.config.isin([f"LIME-linear (σ={s})", f"LIME-linear (σ={s:g})"])].iloc[0] for s in sigmas]
        sm = sub[sub.config == "V1-small (σ=0.5, d2×w64)"].iloc[0]

        for col_i, (metric, ylabel) in enumerate(
            (("path_gcos", "Path gradient cosine"), ("infidelity", "Mask infidelity (lower = better)"), ("input_free_vs_ig", "Input-free Spearman vs Direct IG"))
        ):
            ax[row_i, col_i].plot(sigmas, [r[metric] for r in v1_sig], "o-", color="#f58518", lw=2, label="V1 (d4×w128)")
            ax[row_i, col_i].plot(sigmas, [r[metric] for r in lin_sig], "s--", color="#d62728", lw=2, label="LIME-linear")
            ax[row_i, col_i].scatter([0.5], [sm[metric]], marker="D", s=70, color="#54a24b", zorder=5, label="V1-small (d2×w64, σ=0.5)")
            ax[row_i, col_i].set_xticks(sigmas)
            ax[row_i, col_i].set_xlabel("neighborhood σ")
            ax[row_i, col_i].set_ylabel(ylabel)
            ax[row_i, col_i].set_title(f"{ds_lab}: {metric.replace('_', ' ')}")
            ax[row_i, col_i].grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("Neighborhood σ and Surrogate Size Ablation on Downstream Explanations (40 pts each)")
    fig.tight_layout()
    fig.savefig(FIG / "option2_fig3_sigma_size_lime.png", dpi=150)
    plt.close(fig)
    print("Finished sigma/size ablation and LIME cross-check!")


if __name__ == "__main__":
    main()
