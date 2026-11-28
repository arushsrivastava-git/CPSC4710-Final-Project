"""Covertype IG-path diagnosis & path-augmented Sobolev test.

Part A (all 100 Covertype test points):
  Checks how distance from x' = 0 (||x0||) relates to V1's path_gcos and infidelity gap vs Direct IG,
  and tests whether using an in-ball baseline x'_ball (projecting x' = 0 onto the sigma * sqrt(d)
  boundary around x0) eliminates the Covertype infidelity gap on the existing saved V1 models.

Part B (20 Covertype test points: 10 worst path_gcos + 10 stratified across path_gcos):
  Tests whether training V1 with the SAME 4,000-sample budget split as 3,200 Gaussian (sigma=0.5)
  samples + 800 noisy IG-path samples (800+200 val) closes the Covertype IG infidelity and
  agreement gap relative to Direct IG.

Usage:
    .venv/bin/python scripts/test_covertype_path_fix.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.datasets import prepare_data  # noqa: E402
from src.explainers.gradient import integrated_gradients  # noqa: E402
from src.metrics.explanation_metrics import bootstrap_ci, input_free_spearman, mask_infidelity  # noqa: E402
from src.metrics.faithfulness import fid_curves, fid_summary, total_effect  # noqa: E402
from src.models.tab_resnet import load_checkpoint  # noqa: E402
from src.neighborhoods import sample_neighborhood, teacher_signals  # noqa: E402
from src.surrogates.mlp import SurrogateConfig, fidelity_metrics, train_surrogate  # noqa: E402
from src.surrogates.store import load_surrogate_for  # noqa: E402
from src.utils.repro import PROJECT_ROOT, load_config  # noqa: E402

TAB = PROJECT_ROOT / "report" / "tables"
FIG = PROJECT_ROOT / "report" / "figures"


@torch.no_grad()
def fvals(model, X: np.ndarray) -> np.ndarray:
    return model(torch.as_tensor(np.atleast_2d(X), dtype=torch.float32)).numpy().astype(np.float64)


def in_ball_baseline(x0: np.ndarray, sigma: float = 0.5) -> np.ndarray:
    """Closest point to 0 inside the sphere of radius R = sigma * sqrt(d) around x0."""
    R = sigma * np.sqrt(len(x0))
    norm = float(np.linalg.norm(x0))
    if norm <= R:
        return np.zeros_like(x0)
    return x0 * (1.0 - R / norm)


def sample_ig_path(x0: np.ndarray, n: int, noise_sigma: float, rng: np.random.Generator) -> np.ndarray:
    alphas = rng.uniform(0.0, 1.0, size=(n, 1))
    return alphas * x0[None, :] + noise_sigma * rng.standard_normal((n, len(x0)))


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rng_stat = np.random.default_rng(12345)

    tcfg = load_config(PROJECT_ROOT / "runs" / "target_covtype_binary_resnet" / "config.yaml")["data"]
    data = prepare_data(
        tcfg["name"],
        split_seed=tcfg["split_seed"],
        val_frac=tcfg["val_frac"],
        test_frac=tcfg["test_frac"],
        log1p=tcfg.get("log1p", False),
        max_samples=tcfg.get("max_samples"),
    )
    target, _ = load_checkpoint(PROJECT_ROOT / "runs" / "target_covtype_binary_resnet" / "seed_0" / "model.pt")
    batt = np.load(PROJECT_ROOT / "runs" / "baselines" / "attributions.npz")
    satt = np.load(PROJECT_ROOT / "runs" / "surrogate_explainers" / "attributions.npz")
    fid_df = pd.read_csv(PROJECT_ROOT / "runs" / "surrogates_final_ck0" / "per_point.csv")
    cov_v1_fid = fid_df[(fid_df.dataset == "covtype_binary") & (fid_df.config == "v1")].sort_values("point").reset_index(drop=True)
    pts = batt["covtype_binary/points"]
    assert np.array_equal(pts, cov_v1_fid.point.to_numpy())

    # ---------------- Part A: Distance ||x0|| link & in-ball baseline (all 100 Covertype points) ----------------
    part_a_rows = []
    for i, pi in enumerate(pts):
        pi_int = int(pi)
        x0 = data.X_test[pi_int]
        d = len(x0)
        b_in = in_ball_baseline(x0, sigma=0.5)
        g_v1, _ = load_surrogate_for("covtype_binary", pi_int, "v1")

        # Existing x'=0 IG
        a_t_0 = batt["covtype_binary/ig"][i]
        a_g_0 = satt["covtype_binary/v1_ig"][i]
        # In-ball baseline IG
        a_t_in = integrated_gradients(target, x0, baseline=b_in, steps=100)
        a_g_in = integrated_gradients(g_v1, x0, baseline=b_in, steps=100)

        rng_m = np.random.default_rng([0, pi_int, 7])
        masks = rng_m.random((256, d)) < 0.5
        f0 = float(fvals(target, x0)[0])
        f_m0 = fvals(target, np.where(masks, 0.0, x0))
        f_min = fvals(target, np.where(masks, b_in[None, :], x0[None, :]))

        inf_t_0 = mask_infidelity(f0, f_m0, masks, a_t_0)["infidelity"]
        inf_g_0 = mask_infidelity(f0, f_m0, masks, a_g_0)["infidelity"]
        inf_t_in = mask_infidelity(f0, f_min, masks, a_t_in)["infidelity"]
        inf_g_in = mask_infidelity(f0, f_min, masks, a_g_in)["infidelity"]

        part_a_rows.append(
            {
                "point": pi_int,
                "x0_norm": float(np.linalg.norm(x0)),
                "path_gcos": float(cov_v1_fid.loc[i, "path_gcos"]),
                "in_cloud_gcos": float(cov_v1_fid.loc[i, "gcos"]),
                "inf_t_0": inf_t_0,
                "inf_g_0": inf_g_0,
                "inf_t_inball": inf_t_in,
                "inf_g_inball": inf_g_in,
                "sp_free_0": input_free_spearman(a_g_0, a_t_0, x0),
                "sp_free_inball": input_free_spearman(a_g_in, a_t_in, x0 - b_in),
                "sp_raw_0": float(spearmanr(np.abs(a_g_0), np.abs(a_t_0)).statistic),
                "sp_raw_inball": float(spearmanr(np.abs(a_g_in), np.abs(a_t_in)).statistic),
            }
        )
    pa = pd.DataFrame(part_a_rows)
    rho_norm_path = spearmanr(pa.x0_norm, pa.path_gcos)
    rho_norm_gap = spearmanr(pa.x0_norm, pa.inf_g_0 - pa.inf_t_0)

    pa_summary = pd.DataFrame(
        [
            {
                "IG baseline": "x' = 0 (global mean)",
                "Direct IG infid": f"{pa.inf_t_0.mean():.2f}",
                "V1 IG infid": f"{pa.inf_g_0.mean():.2f}",
                "V1 - Direct infid [95% CI]": "{:.2f} [{:.2f}, {:.2f}]".format(*bootstrap_ci(pa.inf_g_0 - pa.inf_t_0, rng=rng_stat)),
                "Wilcoxon p": float(wilcoxon(pa.inf_g_0 - pa.inf_t_0).pvalue),
                "Raw Spearman (V1 vs Direct)": "{:.3f} [{:.3f}, {:.3f}]".format(*bootstrap_ci(pa.sp_raw_0, rng=rng_stat)),
            },
            {
                "IG baseline": "x'_ball (projected onto σ√d ball)",
                "Direct IG infid": f"{pa.inf_t_inball.mean():.2f}",
                "V1 IG infid": f"{pa.inf_g_inball.mean():.2f}",
                "V1 - Direct infid [95% CI]": "{:.2f} [{:.2f}, {:.2f}]".format(*bootstrap_ci(pa.inf_g_inball - pa.inf_t_inball, rng=rng_stat)),
                "Wilcoxon p": float(wilcoxon(pa.inf_g_inball - pa.inf_t_inball).pvalue),
                "Raw Spearman (V1 vs Direct)": "{:.3f} [{:.3f}, {:.3f}]".format(*bootstrap_ci(pa.sp_raw_inball, rng=rng_stat)),
            },
        ]
    )
    pa_summary.to_csv(TAB / "covertype_path_baseline_test.csv", index=False)
    print("Part A (100 Covertype pts):")
    print(f"  Spearman(||x0||, path_gcos) = {rho_norm_path.statistic:.3f} (p={rho_norm_path.pvalue:.2e})")
    print(f"  Spearman(||x0||, V1_infid - Direct_infid) = {rho_norm_gap.statistic:.3f} (p={rho_norm_gap.pvalue:.2e})")
    print(pa_summary.to_string(index=False))

    # ---------------- Part B: Path-augmented V1 training on 20 Covertype points ----------------
    # Pick 10 worst path_gcos + 10 evenly spaced across the remaining 90 points
    order_pg = np.argsort(cov_v1_fid.path_gcos.to_numpy())
    worst10 = order_pg[:10]
    rest10 = order_pg[10:][np.linspace(0, len(order_pg) - 11, 10, dtype=int)]
    sel_idx = np.concatenate([worst10, rest10])

    v1_yaml = load_config(PROJECT_ROOT / "configs" / "surrogate_v1.yaml")["surrogate"]
    v1_cfg = SurrogateConfig(**{k: v for k, v in v1_yaml.items() if k in SurrogateConfig.__dataclass_fields__})
    assert v1_cfg.variant == "v1" and v1_cfg.lam == 10.0 and v1_cfg.width == 128
    t0 = time.time()
    pb_rows = []

    for idx_pos in sel_idx:
        pi_int = int(pts[idx_pos])
        x0 = data.X_test[pi_int]
        d = len(x0)

        # Standard V1 (already saved)
        g_std, _ = load_surrogate_for("covtype_binary", pi_int, "v1")
        # Path-augmented V1 with identical 4,000 train + 1,000 val budget
        rng = np.random.default_rng([777, pi_int])
        Ztr_cloud = sample_neighborhood(x0, 0.5, 3200, rng)
        Ztr_path = sample_ig_path(x0, 800, 0.1, rng)
        Ztr = np.vstack([Ztr_cloud, Ztr_path])
        Zva = np.vstack([sample_neighborhood(x0, 0.5, 800, rng), sample_ig_path(x0, 200, 0.1, rng)])
        ftr, Gtr = teacher_signals(target, Ztr)
        fva, Gva = teacher_signals(target, Zva)

        g_path, _ = train_surrogate(v1_cfg, x0, 0.5, Ztr, ftr, Gtr, Zva, fva, Gva, seed=pi_int)

        # Held-out evaluation: 5,000 in-cloud + 50 exact IG path points
        Zev = sample_neighborhood(x0, 0.5, 5000, rng)
        fev, Gev = teacher_signals(target, Zev)
        alphas = np.linspace(0.0, 1.0, 50)[1:, None] if False else np.linspace(1.0 / 50.0, 1.0, 50)[:, None]
        Zpath_ev = alphas * x0[None, :]
        fpath_ev, Gpath_ev = teacher_signals(target, Zpath_ev)
        f0_arr, G0_arr = teacher_signals(target, x0[None, :])

        m_std = fidelity_metrics(g_std, x0, float(f0_arr[0]), G0_arr[0], Zev, fev, Gev, Zpath_ev, fpath_ev, Gpath_ev)
        m_aug = fidelity_metrics(g_path, x0, float(f0_arr[0]), G0_arr[0], Zev, fev, Gev, Zpath_ev, fpath_ev, Gpath_ev)

        # IG + scoring against target ResNet
        a_tig = batt["covtype_binary/ig"][idx_pos]
        a_std = satt["covtype_binary/v1_ig"][idx_pos]
        a_aug = integrated_gradients(g_path, x0, steps=100)

        te = total_effect(target, x0)
        fp_t, fm_t = fid_curves(target, x0, a_tig)
        fp_s, fm_s = fid_curves(target, x0, a_std)
        fp_a, fm_a = fid_curves(target, x0, a_aug)

        rng_m = np.random.default_rng([0, pi_int, 7])
        masks = rng_m.random((256, d)) < 0.5
        f0 = float(fvals(target, x0)[0])
        f_m = fvals(target, np.where(masks, 0.0, x0))

        pb_rows.append(
            {
                "point": pi_int,
                "group": "worst_10" if idx_pos in worst10 else "stratified_10",
                "v1_cloud_gcos": m_std["gcos"],
                "v1path_cloud_gcos": m_aug["gcos"],
                "v1_path_gcos": m_std["path_gcos"],
                "v1path_path_gcos": m_aug["path_gcos"],
                "v1_te_err": abs(total_effect(g_std, x0) - te),
                "v1path_te_err": abs(total_effect(g_path, x0) - te),
                "target_infid": mask_infidelity(f0, f_m, masks, a_tig)["infidelity"],
                "v1_infid": mask_infidelity(f0, f_m, masks, a_std)["infidelity"],
                "v1path_infid": mask_infidelity(f0, f_m, masks, a_aug)["infidelity"],
                "v1_fid_minus": fid_summary(fp_s, fm_s, te)["fid_minus_auc"],
                "v1path_fid_minus": fid_summary(fp_a, fm_a, te)["fid_minus_auc"],
                "target_fid_minus": fid_summary(fp_t, fm_t, te)["fid_minus_auc"],
                "v1_sp_free": input_free_spearman(a_std, a_tig, x0),
                "v1path_sp_free": input_free_spearman(a_aug, a_tig, x0),
            }
        )
    pb = pd.DataFrame(pb_rows)
    pb.to_csv(TAB / "covertype_path_augmented_20pts.csv", index=False)
    print(f"Part B finished 20 fits in {time.time() - t0:.1f}s")

    pb_summ = []
    for grp, sub in [("All 20 pts", pb), ("10 worst path_gcos", pb[pb.group == "worst_10"]), ("10 stratified", pb[pb.group == "stratified_10"])]:
        pb_summ.append(
            {
                "subset": grp,
                "cloud gcos (V1 -> V1+path)": f"{sub.v1_cloud_gcos.mean():.3f} -> {sub.v1path_cloud_gcos.mean():.3f}",
                "path gcos (V1 -> V1+path)": f"{sub.v1_path_gcos.mean():.3f} -> {sub.v1path_path_gcos.mean():.3f}",
                "|Δ total effect| (V1 -> V1+path)": f"{sub.v1_te_err.mean():.2f} -> {sub.v1path_te_err.mean():.2f}",
                "infidelity (Direct | V1 -> V1+path)": f"{sub.target_infid.mean():.2f} | {sub.v1_infid.mean():.2f} -> {sub.v1path_infid.mean():.2f}",
                "fid- (Direct | V1 -> V1+path)": f"{sub.target_fid_minus.mean():.2f} | {sub.v1_fid_minus.mean():.2f} -> {sub.v1path_fid_minus.mean():.2f}",
                "input-free Spearman (V1 -> V1+path)": f"{sub.v1_sp_free.mean():.3f} -> {sub.v1path_sp_free.mean():.3f}",
            }
        )
    pb_summ_df = pd.DataFrame(pb_summ)
    pb_summ_df.to_csv(TAB / "covertype_path_augmented_summary.csv", index=False)
    (TAB / "covertype_path_augmented_summary.md").write_text(
        "| " + " | ".join(pb_summ_df.columns) + " |\n|" + "|".join("---" for _ in pb_summ_df.columns) + "|\n"
        + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for _, r in pb_summ_df.iterrows()) + "\n"
    )
    print(pb_summ_df.to_string(index=False))

    # Figure: 3-panel diagnosis + fix
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].scatter(pa.x0_norm, pa.path_gcos, s=16, alpha=0.75, color="#f58518")
    ax[0].axvline(0.5 * np.sqrt(10), color="k", ls="--", lw=1.0, label="cloud radius σ√d = 1.58")
    ax[0].set_xlabel("distance ||x0|| from baseline x'=0")
    ax[0].set_ylabel("V1 path gradient cosine")
    ax[0].set_title(f"Distance drives path failure\n(Spearman = {rho_norm_path.statistic:.2f})")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    # Part A bar: Infidelity with x'=0 vs x'_ball
    xpos = np.arange(2)
    ax[1].bar(xpos - 0.17, [pa.inf_t_0.mean(), pa.inf_t_inball.mean()], width=0.34, color="#1f77b4", label="Direct IG")
    ax[1].bar(xpos + 0.17, [pa.inf_g_0.mean(), pa.inf_g_inball.mean()], width=0.34, color="#f58518", label="V1 IG")
    ax[1].set_xticks(xpos)
    ax[1].set_xticklabels(["Global x' = 0\n(outside ball)", "Local x'_ball\n(inside σ√d ball)"])
    ax[1].set_ylabel("Mask infidelity (lower = better)")
    ax[1].set_title("Part A (100 pts): staying inside ball\nerases the V1 vs Direct IG gap")
    ax[1].legend(fontsize=8)
    ax[1].grid(axis="y", alpha=0.3)

    # Part B bar: V1 vs V1+path vs Direct IG (20 pts)
    methods_b = ["Direct IG", "V1 IG\n(cloud only)", "V1+path IG\n(3200 cloud + 800 path)"]
    vals_b = [pb.target_infid.mean(), pb.v1_infid.mean(), pb.v1path_infid.mean()]
    cols_b = ["#1f77b4", "#f58518", "#54a24b"]
    ax[2].bar(range(3), vals_b, color=cols_b)
    for k, v in enumerate(vals_b):
        ax[2].text(k, v + 0.3, f"{v:.2f}", ha="center", fontsize=9)
    ax[2].set_xticks(range(3))
    ax[2].set_xticklabels(methods_b, fontsize=8.5)
    ax[2].set_ylabel("Mask infidelity at x'=0 (lower = better)")
    ax[2].set_title(f"Part B (20 pts): path_gcos {pb.v1_path_gcos.mean():.2f} -> {pb.v1path_path_gcos.mean():.2f}\n& agreement {pb.v1_sp_free.mean():.2f} -> {pb.v1path_sp_free.mean():.2f}")
    ax[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Covertype IG-Path Diagnosis and Fix")
    fig.tight_layout()
    fig.savefig(FIG / "covertype_path_fix.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
