"""Full interpretability analysis of V0-V3 surrogates vs Direct IG and LIME-linear baselines.

Reads:
  runs/baselines/ (per_point.csv, attributions.npz, config.yaml)
  runs/surrogate_explainers/ (per_point.csv, attributions.npz, config.yaml)
  runs/surrogates_final_ck0/per_point.csv (surrogate fidelity, path_gcos, etc.)

Writes:
  report/tables/surrogate_exp_*.{csv,md}
  report/figures/surrogate_exp_fig*.png

Usage:
  .venv/bin/python scripts/analyze_surrogate_explainers.py --config configs/surrogate_explainers.yaml
"""
from __future__ import annotations

import argparse
import sys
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
from src.explainers.gradient import gradient_times_input, integrated_gradients, smoothgrad  # noqa: E402
from src.metrics.explanation_metrics import (  # noqa: E402
    agreement_stats,
    bootstrap_ci,
    holm_adjust,
    input_free_spearman,
    mask_infidelity,
)
from src.metrics.faithfulness import fid_curves, fid_summary, total_effect  # noqa: E402
from src.models.tab_resnet import load_checkpoint  # noqa: E402
from src.neighborhoods import sample_neighborhood, teacher_signals  # noqa: E402
from src.surrogates.linear import fit_linear_surrogate  # noqa: E402
from src.surrogates.store import load_surrogate_for  # noqa: E402
from src.utils.repro import PROJECT_ROOT, config_hash, environment_info, load_config, write_json  # noqa: E402

DSNAME = {"breast_cancer": "Breast Cancer", "spambase": "Spambase", "magic": "MAGIC", "covtype_binary": "Covertype"}
BASE_METHODS = ["ig", "smoothgrad_x_input", "smoothgrad", "grad_x_input", "lime_linear@0.25", "lime_linear@0.5", "random"]
VARIANTS = ["v0", "v1", "v2", "v3"]
EXPLAINERS = ["ig", "smoothgrad_x_input", "smoothgrad", "grad_x_input"]
SURR_METHODS = [f"{v}_{e}" for v in VARIANTS for e in EXPLAINERS]
ALL_METHODS = BASE_METHODS + SURR_METHODS

LABEL = {
    "ig": "Direct IG",
    "smoothgrad_x_input": "Direct SG×in",
    "smoothgrad": "Direct SG",
    "grad_x_input": "Direct Grad×in",
    "lime_linear@0.25": "LIME-linear σ=0.25",
    "lime_linear@0.5": "LIME-linear σ=0.5",
    "random": "Random",
    **{f"{v}_{e}": f"{v.upper()} { {'ig': 'IG', 'smoothgrad_x_input': 'SG×in', 'smoothgrad': 'SG', 'grad_x_input': 'Grad×in'}[e] }"
       for v in VARIANTS for e in EXPLAINERS},
}

COLOR = {
    "ig": "#1f77b4",
    "smoothgrad_x_input": "#2ca02c",
    "smoothgrad": "#9ecae1",
    "grad_x_input": "#98df8a",
    "lime_linear@0.25": "#ffbb78",
    "lime_linear@0.5": "#d62728",
    "random": "#7f7f7f",
    "v0_ig": "#4c78a8",
    "v0_smoothgrad_x_input": "#72b7b2",
    "v1_ig": "#f58518",
    "v1_smoothgrad_x_input": "#e45756",
    "v2_ig": "#54a24b",
    "v3_ig": "#b279a2",
}

OUT = PROJECT_ROOT / "report"
FIG, TAB = OUT / "figures", OUT / "tables"
RNG = np.random.default_rng(12345)


def fmt_ci(m: float, lo: float, hi: float, nd: int = 2) -> str:
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def save_table(df: pd.DataFrame, name: str, floatfmt: str = "%.3f", note: str = "") -> None:
    df.to_csv(TAB / f"{name}.csv", index=False)
    cols = list(df.columns)
    lines = []
    if note:
        lines.extend([note, ""])
    lines.extend(["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"])
    for _, r in df.iterrows():
        cells = [
            ("n/a" if np.isnan(v) else floatfmt % v) if isinstance(v, (float, np.floating)) and not isinstance(v, bool) else str(v)
            for v in r
        ]
        lines.append("| " + " | ".join(cells) + " |")
    (TAB / f"{name}.md").write_text("\n".join(lines) + "\n")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    b_dir = PROJECT_ROOT / "runs" / cfg["baselines_run"]
    s_dir = PROJECT_ROOT / "runs" / cfg["run_name"]
    bcfg = load_config(b_dir / "config.yaml")
    batt = np.load(b_dir / "attributions.npz")
    satt = np.load(s_dir / "attributions.npz")
    bpp = pd.read_csv(b_dir / "per_point.csv")
    spp = pd.read_csv(s_dir / "per_point.csv")
    fid_df = pd.read_csv(PROJECT_ROOT / "runs" / cfg["surrogate_fidelity_run"] / "per_point.csv")
    sroot = PROJECT_ROOT / cfg["surrogates_root"]

    datasets = list(cfg["targets"])
    # Unified per-point faithfulness dataframe
    pp_all = pd.concat(
        [
            bpp[["dataset", "point", "method", "total_effect", "ig_completeness_error", "fid_plus_auc", "fid_minus_auc"]],
            spp[["dataset", "point", "method", "total_effect", "ig_completeness_error", "fid_plus_auc", "fid_minus_auc"]],
        ],
        ignore_index=True,
    )

    curves = {}
    ctxs = {}
    rows_agree, rows_matched_agree, rows_inf, rows_sens, rows_alt, rows_corr = [], [], [], [], [], []
    inf_per_point_rows = []
    agree_per_point_rows = []

    sens_methods = [
        "ig",
        "smoothgrad_x_input",
        "grad_x_input",
        "lime_linear@0.5",
        "v0_ig",
        "v0_smoothgrad_x_input",
        "v1_ig",
        "v1_smoothgrad_x_input",
        "v2_ig",
        "v3_ig",
    ]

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
        assert np.array_equal(ck["idx_test"], data.idx_test)
        pts = batt[f"{ds}/points"]
        assert np.array_equal(pts, satt[f"{ds}/points"])

        A = {m: batt[f"{ds}/{m}"] for m in BASE_METHODS}
        for m in SURR_METHODS:
            A[m] = satt[f"{ds}/{m}"]
        ctxs[ds] = (model, data, pts, A)

        d, n = data.n_features, len(pts)
        X0 = data.X_test[pts]
        f0 = fvals(model, X0)

        # 1) Deletion / insertion curves for plotted methods
        curve_methods = ["ig", "lime_linear@0.5", "v0_ig", "v1_ig", "v1_smoothgrad_x_input", "v2_ig", "v3_ig", "random"]
        cp = {m: np.zeros((n, d + 1)) for m in curve_methods}
        cm = {m: np.zeros((n, d + 1)) for m in curve_methods}
        for m in curve_methods:
            for i in range(n):
                cp[m][i], cm[m][i] = fid_curves(model, X0[i], A[m][i])
        curves[ds] = (cp, cm)

        # 2) Agreement with Direct IG (raw + input-free) and matched direct explainers
        ig_ref = A["ig"]
        for m in ALL_METHODS:
            is_free = m in ("smoothgrad", "v0_smoothgrad", "v1_smoothgrad", "v2_smoothgrad", "v3_smoothgrad")
            sp, kt, top3, top5, sg, sp_free, sp_free_sg = [], [], [], [], [], [], []
            for i in range(n):
                ag = agreement_stats(A[m][i], ig_ref[i], topk=tuple(cfg["topk"]))
                sp.append(1.0 if m == "ig" else ag["spearman"])
                kt.append(1.0 if m == "ig" else ag["kendall"])
                top3.append(ag["top3_overlap"])
                top5.append(ag["top5_overlap"])
                sg.append(ag["sign_top5"])
                sf_ig = input_free_spearman(A[m][i], ig_ref[i], X0[i], attr_is_input_free=is_free)
                sf_sg = input_free_spearman(
                    A[m][i], A["smoothgrad"][i], X0[i], attr_is_input_free=is_free, ref_is_input_free=True
                )
                sp_free.append(sf_ig)
                sp_free_sg.append(sf_sg)
                agree_per_point_rows.append(
                    {
                        "dataset": ds,
                        "point": int(pts[i]),
                        "method": m,
                        "spearman_vs_ig": sp[-1],
                        "input_free_vs_ig": sf_ig,
                        "input_free_vs_sg": sf_sg,
                        "sign_top5": ag["sign_top5"],
                    }
                )
            rows_agree.append(
                {
                    "dataset": ds,
                    "method": m,
                    "spearman": bootstrap_ci(sp, rng=RNG),
                    "kendall": bootstrap_ci(kt, rng=RNG),
                    "top3": bootstrap_ci(top3, rng=RNG),
                    "top5": bootstrap_ci(top5, rng=RNG),
                    "sign_top5": bootstrap_ci(sg, rng=RNG),
                    "input_free_ig": bootstrap_ci(sp_free, rng=RNG),
                    "input_free_sg": bootstrap_ci(sp_free_sg, rng=RNG),
                }
            )

        for v in VARIANTS:
            for exp in EXPLAINERS:
                m = f"{v}_{exp}"
                is_free = exp == "smoothgrad"
                sp_m, sf_m, sg_m = [], [], []
                for i in range(n):
                    ag = agreement_stats(A[m][i], A[exp][i], topk=tuple(cfg["topk"]))
                    sp_m.append(ag["spearman"])
                    sg_m.append(ag["sign_top5"])
                    sf_m.append(
                        input_free_spearman(
                            A[m][i], A[exp][i], X0[i], attr_is_input_free=is_free, ref_is_input_free=is_free
                        )
                    )
                rows_matched_agree.append(
                    {
                        "dataset": DSNAME[ds],
                        "variant": v.upper(),
                        "explainer": exp,
                        "Spearman vs direct": fmt_ci(*bootstrap_ci(sp_m, rng=RNG)),
                        "Input-free Spearman vs direct": fmt_ci(*bootstrap_ci(sf_m, rng=RNG)),
                        "Sign agreement (direct top-5)": fmt_ci(*bootstrap_ci(sg_m, rng=RNG)),
                    }
                )

        # 3) Mask infidelity (common random masks per point, identical RNG seed to analyze_baselines.py)
        for i, pi in enumerate(pts):
            rng = np.random.default_rng([cfg["rng_seed"], int(pi), 7])
            masks = rng.random((cfg["infidelity_masks"], d)) < 0.5
            f_masked = fvals(model, np.where(masks, 0.0, X0[i]))
            for m in ALL_METHODS:
                res = mask_infidelity(f0[i], f_masked, masks, A[m][i])
                rec = {"dataset": ds, "method": m, "point": int(pi), **res}
                rows_inf.append(rec)
                inf_per_point_rows.append(rec)

        # 4) Max-sensitivity (first sens_points points, identical RNG seed to analyze_baselines.py)
        # Note: for saved surrogates, perturbations x0 + r are evaluated on the fitted surrogate g itself.
        surr_cache: dict[tuple[str, int], object] = {}
        for i in range(min(cfg["sens_points"], n)):
            pi = int(pts[i])
            rr = np.random.default_rng([cfg["rng_seed"], pi, 11])
            R = cfg["sens_sigma"] * rr.standard_normal((cfg["sens_draws"], d))
            for m in sens_methods:
                base = A[m][i]
                denom = max(float(np.linalg.norm(base)), 1e-12)
                ch = []
                if m in ("ig", "smoothgrad_x_input", "grad_x_input", "lime_linear@0.5"):
                    for r in R:
                        xp = X0[i] + r
                        if m == "ig":
                            ap = integrated_gradients(model, xp, steps=cfg["ig_steps"])
                        elif m == "smoothgrad_x_input":
                            ap = smoothgrad(
                                model, xp, n=cfg["smoothgrad_n"], sigma=cfg["smoothgrad_sigma"], times_input=True, seed=pi
                            )
                        elif m == "grad_x_input":
                            ap = gradient_times_input(model, xp)
                        else:
                            rng_l = np.random.default_rng([bcfg["rng_seed"], pi, 500])
                            Z = sample_neighborhood(xp, 0.5, bcfg["lime_n_fit"], rng_l)
                            fz, _ = teacher_signals(model, Z)
                            ap = fit_linear_surrogate(Z, fz, xp, alpha=bcfg["ridge_alpha"]).w * xp
                        ch.append(np.linalg.norm(ap - base) / denom)
                else:
                    v, exp = m.split("_", 1)
                    if (v, pi) not in surr_cache:
                        surr_cache[(v, pi)], _ = load_surrogate_for(ds, pi, v, cfg["checkpoint_seed"], cfg["sigma"], root=sroot)
                    g = surr_cache[(v, pi)]
                    for r in R:
                        xp = X0[i] + r
                        if exp == "ig":
                            ap = integrated_gradients(g, xp, steps=cfg["ig_steps"])
                        elif exp == "smoothgrad_x_input":
                            ap = smoothgrad(
                                g, xp, n=cfg["smoothgrad_n"], sigma=cfg["smoothgrad_sigma"], times_input=True, seed=pi
                            )
                        elif exp == "grad_x_input":
                            ap = gradient_times_input(g, xp)
                        else:
                            raise ValueError(exp)
                        ch.append(np.linalg.norm(ap - base) / denom)
                rows_sens.append(
                    {"dataset": ds, "method": m, "point": pi, "max_sens": float(np.max(ch)), "mean_sens": float(np.mean(ch))}
                )

        # 5) Alternative removal baseline (opposite-class training mean)
        mu = {c: data.X_train[data.y_train == c].mean(0) for c in (0, 1)}
        alt_methods = ["ig", "lime_linear@0.5", "v0_ig", "v1_ig", "v1_smoothgrad_x_input", "v2_ig", "v3_ig", "random"]
        for i in range(n):
            b_alt = mu[0] if f0[i] >= 0 else mu[1]
            te = total_effect(model, X0[i], b_alt)
            for m in alt_methods:
                fp, fm = fid_curves(model, X0[i], A[m][i], baseline=b_alt)
                rows_alt.append({"dataset": ds, "method": m, "point": int(pts[i]), **fid_summary(fp, fm, te)})

        # 6) Correlated features (RQ5)
        C = np.corrcoef(data.X_train.T)
        corr_methods = [
            "ig",
            "smoothgrad_x_input",
            "lime_linear@0.5",
            "v0_ig",
            "v0_smoothgrad_x_input",
            "v1_ig",
            "v1_smoothgrad_x_input",
        ]
        for i_ in range(d):
            for j_ in range(i_ + 1, d):
                if abs(C[i_, j_]) >= cfg["corr_threshold"]:
                    row = {
                        "dataset": ds,
                        "pair": f"{data.feature_names[i_]} / {data.feature_names[j_]}",
                        "r": float(C[i_, j_]),
                    }
                    order_ig = np.abs(A["ig"][:, i_]) > np.abs(A["ig"][:, j_])
                    for m in corr_methods:
                        ai, aj = np.abs(A[m][:, i_]), np.abs(A[m][:, j_])
                        row[f"share_{m}"] = float(np.mean(ai / np.maximum(ai + aj, 1e-12)))
                        row[f"disagree_{m}"] = float(np.mean((ai > aj) != order_ig))
                    rows_corr.append(row)

        print(f"[analyze] {ds} done", flush=True)

    inf_df = pd.DataFrame(inf_per_point_rows)
    agree_df = pd.DataFrame(agree_per_point_rows)
    sens_df = pd.DataFrame(rows_sens)
    alt_df = pd.DataFrame(rows_alt)

    # ---------------- Table 1: Main Faithfulness ----------------
    main_methods = [
        "ig",
        "smoothgrad_x_input",
        "smoothgrad",
        "lime_linear@0.25",
        "lime_linear@0.5",
        "v0_ig",
        "v0_smoothgrad_x_input",
        "v1_ig",
        "v1_smoothgrad_x_input",
        "v2_ig",
        "v3_ig",
        "random",
    ]
    rows = []
    for ds in datasets:
        for m in ALL_METHODS:
            sub = pp_all[(pp_all.dataset == ds) & (pp_all.method == m)]
            fp, fm = sub.fid_plus_auc.values, sub.fid_minus_auc.values
            rows.append(
                {
                    "dataset": DSNAME[ds],
                    "method_id": m,
                    "method": LABEL[m],
                    "n": len(sub),
                    "fid+ mean [95% CI]": fmt_ci(*bootstrap_ci(fp, rng=RNG)),
                    "fid+ median": float(np.median(fp)),
                    "fid- mean [95% CI]": fmt_ci(*bootstrap_ci(fm, rng=RNG)),
                    "fid- median": float(np.median(fm)),
                }
            )
    faith_df = pd.DataFrame(rows)
    save_table(faith_df, "surrogate_exp_faithfulness_all", "%.2f", note="All baseline and surrogate explainers evaluated on target ResNet (seed 0).")
    save_table(
        faith_df[faith_df.method_id.isin(main_methods)].drop(columns=["method_id"]),
        "surrogate_exp_faithfulness",
        "%.2f",
        note="Headline faithfulness (fid+ higher = better, fid- lower = better), evaluated on target ResNet (seed 0, x'=0).",
    )

    # ---------------- Table 2: Paired Wilcoxon Tests ----------------
    # Comparisons: (label, method_a, method_b) where diff = a - b
    comparisons = [
        ("V1 IG vs V0 IG", "v1_ig", "v0_ig"),
        ("V1 SG×in vs V0 SG×in", "v1_smoothgrad_x_input", "v0_smoothgrad_x_input"),
        ("V1 SG vs V0 SG", "v1_smoothgrad", "v0_smoothgrad"),
        ("V1 Grad×in vs V0 Grad×in", "v1_grad_x_input", "v0_grad_x_input"),
        ("V1 IG vs LIME-linear (σ=0.5)", "v1_ig", "lime_linear@0.5"),
        ("V0 IG vs LIME-linear (σ=0.5)", "v0_ig", "lime_linear@0.5"),
        ("V1 SG×in vs LIME-linear (σ=0.5)", "v1_smoothgrad_x_input", "lime_linear@0.5"),
        ("V1 IG vs Direct IG", "v1_ig", "ig"),
        ("V0 IG vs Direct IG", "v0_ig", "ig"),
        ("V1 SG×in vs Direct SG×in", "v1_smoothgrad_x_input", "smoothgrad_x_input"),
        ("V1 SG vs Direct SG", "v1_smoothgrad", "smoothgrad"),
        ("V2 IG vs V1 IG", "v2_ig", "v1_ig"),
        ("V3 IG vs V1 IG", "v3_ig", "v1_ig"),
    ]
    # Merge pp_all and inf_df for paired testing across fid+, fid-, and infidelity_opt
    paired_base = pp_all.merge(inf_df[["dataset", "point", "method", "infidelity", "infidelity_opt"]], on=["dataset", "point", "method"])
    paired_rows = []
    for ds in datasets:
        sub_ds = paired_base[paired_base.dataset == ds]
        for metric, mlabel, better in (
            ("fid_plus_auc", "fid+", "higher"),
            ("fid_minus_auc", "fid-", "lower"),
            ("infidelity", "infidelity", "lower"),
            ("infidelity_opt", "infidelity (opt scaled)", "lower"),
        ):
            ps, recs = [], []
            for comp_label, ma, mb in comparisons:
                va = sub_ds[sub_ds.method == ma].sort_values("point")[metric].to_numpy()
                vb = sub_ds[sub_ds.method == mb].sort_values("point")[metric].to_numpy()
                diff = va - vb
                p = safe_wilcoxon(diff)
                mean, lo, hi = bootstrap_ci(diff, rng=RNG)
                win_rate = float(np.mean(diff > 0) if better == "higher" else np.mean(diff < 0))
                ps.append(p)
                recs.append(
                    {
                        "dataset": DSNAME[ds],
                        "metric": mlabel,
                        "comparison (A - B)": comp_label,
                        "mean diff [95% CI]": fmt_ci(mean, lo, hi, 3),
                        "A better rate": f"{win_rate:.0%}",
                        "p (Wilcoxon)": p,
                    }
                )
            for r_, pa in zip(recs, holm_adjust(ps)):
                r_["p (Holm)"] = float(pa)
                paired_rows.append(r_)
    save_table(
        pd.DataFrame(paired_rows),
        "surrogate_exp_paired_tests",
        "%.3g",
        note="Paired tests on identical test points (seed-0 ResNet). Positive diff means A > B (better for fid+, worse for fid-/infidelity).",
    )

    # ---------------- Table 3: Supporting metrics (Infidelity, Sensitivity, Completeness) ----------------
    supp_rows = []
    for ds in datasets:
        for m in main_methods:
            si = inf_df[(inf_df.dataset == ds) & (inf_df.method == m)]
            ss = sens_df[(sens_df.dataset == ds) & (sens_df.method == m)]
            sp_sub = pp_all[(pp_all.dataset == ds) & (pp_all.method == m)]
            te_err = (
                spp[(spp.dataset == ds) & (spp.method == m)]["total_effect_abs_err"].mean()
                if m in SURR_METHODS
                else 0.0
            )
            comp_max = (
                float(sp_sub.ig_completeness_error.max())
                if m in ("ig", "v0_ig", "v1_ig", "v2_ig", "v3_ig")
                else float("nan")
            )
            supp_rows.append(
                {
                    "dataset": DSNAME[ds],
                    "method": LABEL[m],
                    "infidelity mean [95% CI]": fmt_ci(*bootstrap_ci(si.infidelity.values, rng=RNG), 2),
                    "infidelity median": float(np.median(si.infidelity.values)),
                    "opt infidelity mean [95% CI]": fmt_ci(*bootstrap_ci(si.infidelity_opt.values, rng=RNG), 2),
                    "max-sens mean (30 pts)": float(ss.max_sens.mean()) if len(ss) else float("nan"),
                    "max-sens median": float(ss.max_sens.median()) if len(ss) else float("nan"),
                    "IG comp err max": comp_max,
                    "mean |Δ total effect|": float(te_err),
                }
            )
    save_table(
        pd.DataFrame(supp_rows),
        "surrogate_exp_supporting",
        "%.4f",
        note="Infidelity (256 random masks), max-sensitivity (30 pts, 10 draws at sigma=0.1; saved surrogates evaluated with g fixed), IG completeness error, and |Δ total effect| vs target.",
    )

    # ---------------- Table 4: Agreement with Direct IG + Input-free + Matched Direct ----------------
    ag_df = pd.DataFrame(rows_agree)
    ag_out = []
    for _, r in ag_df[ag_df.method.isin([m for m in main_methods if m != "ig"])].iterrows():
        ag_out.append(
            {
                "dataset": DSNAME[r.dataset],
                "method": LABEL[r.method],
                "Spearman vs IG": fmt_ci(*r.spearman),
                "Input-free vs IG": fmt_ci(*r.input_free_ig),
                "Input-free vs SG": fmt_ci(*r.input_free_sg),
                "Kendall vs IG": fmt_ci(*r.kendall),
                "top-3 overlap": fmt_ci(*r.top3),
                "top-5 overlap": fmt_ci(*r.top5),
                "sign agree (IG top-5)": fmt_ci(*r.sign_top5),
            }
        )
    save_table(
        pd.DataFrame(ag_out),
        "surrogate_exp_agreement",
        "%.2f",
        note="Agreement with Direct IG on target (and input-free rank correlation after removing |x0| on |x0| > 0.05).",
    )
    save_table(
        pd.DataFrame(rows_matched_agree),
        "surrogate_exp_matched_agreement",
        "%.2f",
        note="Agreement of each surrogate explainer with the SAME explainer applied directly to the target ResNet.",
    )

    # ---------------- Table 5: Alternative removal baseline ----------------
    alt_out = []
    for ds in datasets:
        for m in ["ig", "lime_linear@0.5", "v0_ig", "v1_ig", "v1_smoothgrad_x_input", "v2_ig", "v3_ig", "random"]:
            sub = alt_df[(alt_df.dataset == ds) & (alt_df.method == m)]
            base = pp_all[(pp_all.dataset == ds) & (pp_all.method == m)]
            alt_out.append(
                {
                    "dataset": DSNAME[ds],
                    "method": LABEL[m],
                    "fid+ (x'=0)": float(base.fid_plus_auc.mean()),
                    "fid+ (opp-class mean)": float(sub.fid_plus_auc.mean()),
                    "fid- (x'=0)": float(base.fid_minus_auc.mean()),
                    "fid- (opp-class mean)": float(sub.fid_minus_auc.mean()),
                }
            )
    save_table(pd.DataFrame(alt_out), "surrogate_exp_removal_baseline", "%.2f")

    # ---------------- Table 6: Correlated features (RQ5) ----------------
    corr_df = pd.DataFrame(rows_corr)
    corr_df["dataset"] = corr_df.dataset.map(DSNAME)
    save_table(corr_df, "surrogate_exp_correlated_features", "%.3f")
    # Summary by dataset across correlated pairs
    corr_summ = []
    for ds_name, g_ in corr_df.groupby("dataset", sort=False):
        r = {"dataset": ds_name, "n pairs": len(g_)}
        for m in ["smoothgrad_x_input", "lime_linear@0.5", "v0_ig", "v0_smoothgrad_x_input", "v1_ig", "v1_smoothgrad_x_input"]:
            r[f"mean order disagree vs IG ({LABEL[m]})"] = float(g_[f"disagree_{m}"].mean())
        corr_summ.append(r)
    save_table(pd.DataFrame(corr_summ), "surrogate_exp_correlated_summary", "%.3f")

    # ---------------- Table 7: Failure / Path-fidelity Link ----------------
    # 7a) Paired comparison: IG(g) vs SmoothGrad×input(g) across variants
    ig_sg_rows = []
    for ds in datasets:
        sub_pp = paired_base[paired_base.dataset == ds]
        sub_ag = agree_df[agree_df.dataset == ds]
        for v in VARIANTS:
            m_ig = f"{v}_ig"
            m_sg = f"{v}_smoothgrad_x_input"
            for metric, lab in (
                ("fid_plus_auc", "fid+ (IG - SG×in)"),
                ("fid_minus_auc", "fid- (IG - SG×in)"),
                ("infidelity", "infidelity (IG - SG×in)"),
            ):
                va = sub_pp[sub_pp.method == m_ig].sort_values("point")[metric].to_numpy()
                vb = sub_pp[sub_pp.method == m_sg].sort_values("point")[metric].to_numpy()
                diff = va - vb
                ig_sg_rows.append(
                    {
                        "dataset": DSNAME[ds],
                        "variant": v.upper(),
                        "metric": lab,
                        "IG mean": float(va.mean()),
                        "SG×in mean": float(vb.mean()),
                        "mean diff [95% CI]": fmt_ci(*bootstrap_ci(diff, rng=RNG), 3),
                        "p (Wilcoxon)": safe_wilcoxon(diff),
                    }
                )
            for metric, lab in (
                ("input_free_vs_ig", "input-free Spearman vs Direct IG (IG - SG×in)"),
                ("sign_top5", "sign agree IG top-5 (IG - SG×in)"),
            ):
                va = sub_ag[sub_ag.method == m_ig].sort_values("point")[metric].to_numpy()
                vb = sub_ag[sub_ag.method == m_sg].sort_values("point")[metric].to_numpy()
                mask = ~np.isnan(va) & ~np.isnan(vb)
                diff = va[mask] - vb[mask]
                ig_sg_rows.append(
                    {
                        "dataset": DSNAME[ds],
                        "variant": v.upper(),
                        "metric": lab,
                        "IG mean": float(va[mask].mean()),
                        "SG×in mean": float(vb[mask].mean()),
                        "mean diff [95% CI]": fmt_ci(*bootstrap_ci(diff, rng=RNG), 3),
                        "p (Wilcoxon)": safe_wilcoxon(diff),
                    }
                )
    save_table(
        pd.DataFrame(ig_sg_rows),
        "surrogate_exp_ig_vs_sg",
        "%.3g",
        note="Paired test of IG(g) vs SmoothGrad×input(g) on the same surrogates. Tests whether low path_gcos hurts IG relative to local SG×in.",
    )

    # 7b) Correlation of path_gcos / gcos with explanation quality & degradation
    # Build joined per-point table for V0..V3 IG and SG×in
    ig_target = paired_base[paired_base.method == "ig"][["dataset", "point", "fid_minus_auc", "fid_plus_auc", "infidelity"]].rename(
        columns={"fid_minus_auc": "target_fid_minus", "fid_plus_auc": "target_fid_plus", "infidelity": "target_infidelity"}
    )
    path_corr_rows = []
    for ds in datasets:
        for v in VARIANTS:
            f_sub = fid_df[(fid_df.dataset == ds) & (fid_df.config == v)][
                ["dataset", "point", "r2", "gcos", "path_r2", "path_gcos", "wide_gcos", "x0_err"]
            ]
            m_ig = f"{v}_ig"
            m_sg = f"{v}_smoothgrad_x_input"
            j_ig = (
                paired_base[(paired_base.dataset == ds) & (paired_base.method == m_ig)]
                .merge(agree_df[(agree_df.dataset == ds) & (agree_df.method == m_ig)], on=["dataset", "point", "method"])
                .merge(f_sub, on=["dataset", "point"])
                .merge(ig_target, on=["dataset", "point"])
            )
            j_sg = paired_base[(paired_base.dataset == ds) & (paired_base.method == m_sg)][
                ["dataset", "point", "fid_minus_auc", "infidelity"]
            ].rename(columns={"fid_minus_auc": "sg_fid_minus", "infidelity": "sg_infidelity"})
            j = j_ig.merge(j_sg, on=["dataset", "point"])
            j["fid_minus_gap_vs_target"] = j["fid_minus_auc"] - j["target_fid_minus"]
            j["infidelity_gap_vs_target"] = j["infidelity"] - j["target_infidelity"]
            j["fid_minus_ig_minus_sg"] = j["fid_minus_auc"] - j["sg_fid_minus"]
            j["infidelity_ig_minus_sg"] = j["infidelity"] - j["sg_infidelity"]

            for xcol in ("path_gcos", "gcos", "path_r2"):
                for ycol in (
                    "input_free_vs_ig",
                    "spearman_vs_ig",
                    "fid_minus_gap_vs_target",
                    "infidelity_gap_vs_target",
                    "fid_minus_ig_minus_sg",
                    "infidelity_ig_minus_sg",
                ):
                    ok = (~np.isnan(j[xcol])) & (~np.isnan(j[ycol]))
                    res = spearmanr(j.loc[ok, xcol], j.loc[ok, ycol])
                    path_corr_rows.append(
                        {
                            "dataset": DSNAME[ds],
                            "variant": v.upper(),
                            "fidelity_metric": xcol,
                            "explanation_metric": ycol,
                            "spearman_rho": float(res.statistic),
                            "p": float(res.pvalue),
                        }
                    )
    save_table(pd.DataFrame(path_corr_rows), "surrogate_exp_path_fidelity_link", "%.3g")

    # 7c) Covertype worst path_gcos points under V1
    cov_f = fid_df[(fid_df.dataset == "covtype_binary") & (fid_df.config == "v1")][
        ["point", "r2", "gcos", "path_r2", "path_gcos", "x0_err"]
    ]
    cov_v1_ig = paired_base[(paired_base.dataset == "covtype_binary") & (paired_base.method == "v1_ig")][
        ["point", "fid_minus_auc", "infidelity"]
    ].rename(columns={"fid_minus_auc": "v1_ig_fid-", "infidelity": "v1_ig_inf"})
    cov_v1_sg = paired_base[(paired_base.dataset == "covtype_binary") & (paired_base.method == "v1_smoothgrad_x_input")][
        ["point", "fid_minus_auc", "infidelity"]
    ].rename(columns={"fid_minus_auc": "v1_sgxin_fid-", "infidelity": "v1_sgxin_inf"})
    cov_tig = paired_base[(paired_base.dataset == "covtype_binary") & (paired_base.method == "ig")][
        ["point", "fid_minus_auc", "infidelity"]
    ].rename(columns={"fid_minus_auc": "target_ig_fid-", "infidelity": "target_ig_inf"})
    cov_ag = agree_df[(agree_df.dataset == "covtype_binary") & (agree_df.method == "v1_ig")][
        ["point", "input_free_vs_ig", "sign_top5"]
    ]
    cov_worst = (
        cov_f.merge(cov_v1_ig, on="point")
        .merge(cov_v1_sg, on="point")
        .merge(cov_tig, on="point")
        .merge(cov_ag, on="point")
        .sort_values("path_gcos")
        .head(10)
    )
    save_table(cov_worst, "surrogate_exp_covertype_worst_path", "%.3f")

    # ============================================================================ FIGURES
    # Fig 1: Faithfulness summary bars
    bar_methods = ["ig", "lime_linear@0.5", "v0_ig", "v1_ig", "v1_smoothgrad_x_input", "v2_ig", "v3_ig", "random"]
    fig, ax = plt.subplots(2, 4, figsize=(18, 7))
    for j, ds in enumerate(datasets):
        for row_i, metric in enumerate(("fid_plus_auc", "fid_minus_auc")):
            for k_, m in enumerate(bar_methods):
                v = pp_all[(pp_all.dataset == ds) & (pp_all.method == m)][metric].values
                mu, lo, hi = bootstrap_ci(v, rng=RNG)
                ax[row_i, j].bar(k_, mu, color=COLOR[m], yerr=[[mu - lo], [hi - mu]], capsize=3)
            ax[row_i, j].set_xticks(range(len(bar_methods)))
            ax[row_i, j].set_xticklabels([LABEL[m] for m in bar_methods], rotation=45, ha="right", fontsize=8)
            ax[row_i, j].grid(axis="y", alpha=0.3)
        ax[0, j].set_title(DSNAME[ds])
    ax[0, 0].set_ylabel("fid+ AUC (logits), higher = better")
    ax[1, 0].set_ylabel("fid- AUC (logits), lower = better")
    fig.suptitle("Faithfulness against Target ResNet: Direct IG, LIME-linear, and V0-V3 Surrogates (95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(FIG / "surrogate_exp_fig1_faithfulness_bars.png", dpi=150)
    plt.close(fig)

    # Fig 2: Deletion and Insertion Curves
    show_curves = ["ig", "lime_linear@0.5", "v0_ig", "v1_ig", "v1_smoothgrad_x_input", "random"]
    fig, ax = plt.subplots(2, 4, figsize=(18, 7))
    for j, ds in enumerate(datasets):
        cp, cm = curves[ds]
        d = cp["ig"].shape[1] - 1
        x = np.arange(d + 1) / d
        for m in show_curves:
            for row_i, cc in enumerate((cp, cm)):
                mu = cc[m].mean(0)
                se = cc[m].std(0, ddof=1) / np.sqrt(len(cc[m]))
                ax[row_i, j].plot(x, mu, color=COLOR[m], label=LABEL[m], lw=1.8, ls="--" if m == "random" else "-")
                ax[row_i, j].fill_between(x, mu - 1.96 * se, mu + 1.96 * se, color=COLOR[m], alpha=0.10)
        ax[0, j].set_title(f"{DSNAME[ds]} (d={d})")
        ax[1, j].set_xlabel("fraction of features k/d")
    ax[0, 0].set_ylabel("fid+ (deletion, higher = better)")
    ax[1, 0].set_ylabel("fid- (insertion, lower = better)")
    ax[0, 0].legend(fontsize=8)
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.suptitle("Deletion and insertion curves: Direct IG vs LIME-linear vs V0/V1 surrogates (95% CI of mean)")
    fig.tight_layout()
    fig.savefig(FIG / "surrogate_exp_fig2_deletion_insertion.png", dpi=150)
    plt.close(fig)

    # Fig 3: Input-free rank agreement with Direct IG & Infidelity
    fig, ax = plt.subplots(2, 4, figsize=(18, 7))
    cmp_methods = ["lime_linear@0.5", "v0_ig", "v0_smoothgrad_x_input", "v1_ig", "v1_smoothgrad_x_input", "v2_ig", "v3_ig"]
    inf_plot_methods = ["ig"] + cmp_methods
    for j, ds in enumerate(datasets):
        # Top: input-free Spearman vs Direct IG
        for k_, m in enumerate(cmp_methods):
            vals = agree_df[(agree_df.dataset == ds) & (agree_df.method == m)].input_free_vs_ig.values
            mu, lo, hi = bootstrap_ci(vals, rng=RNG)
            c = COLOR.get(m, "#7f7f7f")
            ax[0, j].bar(k_, mu, color=c, yerr=[[mu - lo], [hi - mu]], capsize=3)
        ax[0, j].set_xticks(range(len(cmp_methods)))
        ax[0, j].set_xticklabels([LABEL[m] for m in cmp_methods], rotation=45, ha="right", fontsize=8)
        ax[0, j].set_ylim(0, 1.05)
        ax[0, j].grid(axis="y", alpha=0.3)
        ax[0, j].set_title(DSNAME[ds])

        # Bottom: Infidelity (mean with 95% CI)
        for k_, m in enumerate(inf_plot_methods):
            vals = inf_df[(inf_df.dataset == ds) & (inf_df.method == m)].infidelity.values
            mu, lo, hi = bootstrap_ci(vals, rng=RNG)
            c = COLOR.get(m, "#7f7f7f")
            ax[1, j].bar(k_, mu, color=c, yerr=[[mu - lo], [hi - mu]], capsize=3)
        ax[1, j].set_xticks(range(len(inf_plot_methods)))
        ax[1, j].set_xticklabels([LABEL[m] for m in inf_plot_methods], rotation=45, ha="right", fontsize=8)
        ax[1, j].grid(axis="y", alpha=0.3)
    ax[0, 0].set_ylabel("Input-free Spearman vs Direct IG\n(higher = closer to target IG)")
    ax[1, 0].set_ylabel("Mask Infidelity vs target\n(lower = better)")
    fig.suptitle("Explanation alignment (input-free Spearman vs Direct IG) and Mask Infidelity (95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(FIG / "surrogate_exp_fig3_agreement_and_infidelity.png", dpi=150)
    plt.close(fig)

    # Fig 4: Path-fidelity link (Covertype & MAGIC)
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.3))
    for j, ds in enumerate(["magic", "covtype_binary"]):
        f_sub = fid_df[(fid_df.dataset == ds) & (fid_df.config == "v1")][["point", "path_gcos", "gcos"]]
        ag_sub = agree_df[(agree_df.dataset == ds) & (agree_df.method == "v1_ig")][["point", "input_free_vs_ig"]]
        inf_v1_ig = inf_df[(inf_df.dataset == ds) & (inf_df.method == "v1_ig")][["point", "infidelity"]].rename(
            columns={"infidelity": "inf_ig"}
        )
        inf_v1_sg = inf_df[(inf_df.dataset == ds) & (inf_df.method == "v1_smoothgrad_x_input")][["point", "infidelity"]].rename(
            columns={"infidelity": "inf_sg"}
        )
        m_df = f_sub.merge(ag_sub, on="point").merge(inf_v1_ig, on="point").merge(inf_v1_sg, on="point")

        rho_ag = spearmanr(m_df.path_gcos, m_df.input_free_vs_ig, nan_policy="omit").statistic
        ax[j].scatter(m_df.path_gcos, m_df.input_free_vs_ig, s=16, alpha=0.75, color="#f58518")
        ax[j].set_title(f"{DSNAME[ds]}: path gcos vs agreement\n(Spearman = {rho_ag:.2f})")
        ax[j].set_xlabel("V1 path gradient cosine (x'=0 to x0)")
        ax[j].set_ylabel("V1 IG input-free Spearman vs Direct IG" if j == 0 else "")
        ax[j].grid(alpha=0.3)

        diff_inf = m_df.inf_ig - m_df.inf_sg
        rho_in = spearmanr(m_df.path_gcos, diff_inf).statistic
        ax[j + 2].scatter(m_df.path_gcos, diff_inf, s=16, alpha=0.75, color="#e45756")
        ax[j + 2].axhline(0, color="k", lw=0.7)
        ax[j + 2].set_title(f"{DSNAME[ds]}: path gcos vs (IG - SG×in) infid\n(Spearman = {rho_in:.2f})")
        ax[j + 2].set_xlabel("V1 path gradient cosine (x'=0 to x0)")
        ax[j + 2].set_ylabel("Infidelity(V1 IG) − Infidelity(V1 SG×in)" if j == 0 else "")
        ax[j + 2].grid(alpha=0.3)
    fig.suptitle("Does lower IG-path gradient fidelity hurt V1 IG relative to Direct IG and local SmoothGrad×input?")
    fig.tight_layout()
    fig.savefig(FIG / "surrogate_exp_fig4_path_fidelity_link.png", dpi=150)
    plt.close(fig)

    # Fig 5: Attribution maps on typical & worst LIME-vs-IG points for MAGIC and Covertype
    sp05 = bpp[bpp.method == "lime_linear@0.5"]
    map_methods = ["ig", "lime_linear@0.5", "v0_ig", "v1_ig", "v1_smoothgrad_x_input"]
    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    for row_i, ds in enumerate(["magic", "covtype_binary"]):
        model, data, pts, A = ctxs[ds]
        sub = sp05[sp05.dataset == ds].sort_values("point").reset_index(drop=True)
        vals = sub.spearman_vs_ig.values
        for col_i, kind in enumerate(("typical", "worst")):
            idx = int(np.argmin(np.abs(vals - np.median(vals)))) if kind == "typical" else int(np.argmin(vals))
            top = np.argsort(-np.abs(A["ig"][idx]))[:8][::-1]
            h = 0.15
            for k_, m in enumerate(map_methods):
                a = A[m][idx] / max(np.abs(A[m][idx]).sum(), 1e-12)
                ax[row_i, col_i].barh(np.arange(len(top)) + (k_ - 2) * h, a[top], height=h, color=COLOR[m], label=LABEL[m])
            ax[row_i, col_i].set_yticks(np.arange(len(top)))
            ax[row_i, col_i].set_yticklabels([data.feature_names[t] for t in top], fontsize=8)
            ax[row_i, col_i].axvline(0, color="k", lw=0.6)
            ax[row_i, col_i].set_title(f"{DSNAME[ds]} ({kind} LIME-vs-IG point {pts[idx]})", fontsize=10)
            ax[row_i, col_i].set_xlabel("signed share of total |attribution|")
    ax[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Attribution maps on nonlinear datasets: Direct IG vs LIME-linear vs V0/V1 surrogates")
    fig.tight_layout()
    fig.savefig(FIG / "surrogate_exp_fig5_attribution_maps.png", dpi=150)
    plt.close(fig)

    write_json(
        {"config": cfg, "config_hash": config_hash(cfg), "environment": environment_info()},
        OUT / "surrogate_exp_analysis_record.json",
    )
    print("Finished surrogate explainer analysis; tables in", TAB, "figures in", FIG)


if __name__ == "__main__":
    main()
