"""Tables and figures for the V0-V3 surrogate report (non-interpretability: surrogate fidelity, robustness, cost).

Reads the per-point results of the final runs (scripts/run_surrogate_ablation.py with the frozen configs, scored
on the TEST points) and writes report/tables/surrogate_*.{csv,md} and report/figures/surrogate_*.png.

Configs expected in each run: linear (LIME-style ridge), v0, v1, v2, v3.
Usage: .venv/bin/python scripts/analyze_surrogates.py --runs surrogates_final_ck0 surrogates_final_ck1 surrogates_final_ck2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.repro import PROJECT_ROOT  # noqa: E402

TAB, FIG = PROJECT_ROOT / "report" / "tables", PROJECT_ROOT / "report" / "figures"
NAMES = {"linear": "Linear (LIME-style)", "v0": "V0 (output only)", "v1": "V1 (Sobolev)", "v2": "V2 (cosine grad)", "v3": "V3 (Sobolev+MMD)"}
DS_NAMES = {"breast_cancer": "Breast Cancer", "spambase": "Spambase", "magic": "MAGIC", "covtype_binary": "Covertype"}
COLORS = {"linear": "#8c8c8c", "v0": "#4c78a8", "v1": "#f58518", "v2": "#54a24b", "v3": "#b279a2"}
GATE = {"r2": 0.9, "gcos": 0.8}
STRICT = {"r2": 0.95, "gcos": 0.9}


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    return tuple(np.percentile(rng.choice(x, size=(n, len(x)), replace=True).mean(1), [2.5, 97.5]))


def md_table(df: pd.DataFrame, floatfmt=".4f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join((format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)) for v in r) + " |")
    return "\n".join(lines) + "\n"


def save(df: pd.DataFrame, name: str, floatfmt=".4f", note: str = ""):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.md").write_text((note + "\n\n" if note else "") + md_table(df, floatfmt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--main_ckpt", type=int, default=0, help="checkpoint seed used for the single-seed tables")
    ap.add_argument("--timing_run", default=None, help="run with clean single-worker timings (cost table and figure use it; the "
                    "train_seconds of the scoring runs are wall time under heavy machine load, D49)")
    args = ap.parse_args()
    df = pd.concat([pd.read_csv(PROJECT_ROOT / "runs" / r / "per_point.csv").assign(run=r) for r in args.runs], ignore_index=True)
    variants = [v for v in NAMES if v in set(df.config)]
    datasets = [d for d in DS_NAMES if d in set(df.dataset)]
    df["gate"] = (df.r2 >= GATE["r2"]) & (df.gcos >= GATE["gcos"])
    df["strict"] = (df.r2 >= STRICT["r2"]) & (df.gcos >= STRICT["gcos"])
    main = df[df.ckpt_seed == args.main_ckpt]
    FIG.mkdir(parents=True, exist_ok=True)

    # ---------------- T1: headline, main checkpoint seed, macro-average over datasets ----------------
    cols = ["r2", "class_agree", "gcos", "grel", "x0_err", "gcos_x0", "path_r2", "path_gcos", "wide_r2", "wide_gcos", "gate", "strict",
            "train_seconds", "epochs_run", "n_params"]
    cols = [c for c in cols if c in main.columns]
    per_ds = main.groupby(["config", "dataset"])[cols].mean().reset_index()
    macro = per_ds.groupby("config")[cols].mean().loc[variants]
    macro.insert(0, "surrogate", [NAMES[v] for v in variants])
    macro = macro.rename(columns={"r2": "R^2", "class_agree": "class agree", "gcos": "grad cos", "grel": "grad rel err", "x0_err": "|err| at x0",
                                  "gcos_x0": "grad cos at x0", "path_r2": "path R^2", "path_gcos": "path grad cos", "wide_r2": "2x-wide R^2",
                                  "wide_gcos": "2x-wide grad cos", "gate": "pass gate", "strict": "pass strict gate",
                                  "train_seconds": "train s", "epochs_run": "epochs", "n_params": "params"})
    save(macro, "surrogate_headline", note=f"Test points, ResNet checkpoint seed {args.main_ckpt}. Mean over points within a dataset, then equally over datasets. "
         f"Gate = R^2 >= {GATE['r2']} and grad cos >= {GATE['gcos']}; strict = R^2 >= {STRICT['r2']} and grad cos >= {STRICT['gcos']}.")

    # ---------------- T2: per dataset, mean with 95% bootstrap CI over points ----------------
    rows = []
    for ds in datasets:
        for v in variants:
            sub = main[(main.dataset == ds) & (main.config == v)]
            r = {"dataset": DS_NAMES[ds], "surrogate": NAMES[v], "n points": len(sub)}
            for m, lab in [("r2", "R^2"), ("gcos", "grad cos"), ("grel", "grad rel err"), ("path_gcos", "path grad cos"), ("wide_gcos", "2x-wide grad cos")]:
                if m in sub:
                    lo, hi = boot_ci(sub[m])
                    r[lab] = f"{sub[m].mean():.4f} [{lo:.4f}, {hi:.4f}]"
            r["rmse (logits)"] = sub["rmse"].mean()
            r["pass gate"] = f"{sub.gate.mean():.0%}"
            r["train s"] = sub.train_seconds.mean()
            rows.append(r)
    save(pd.DataFrame(rows), "surrogate_by_dataset", floatfmt=".3f",
         note=f"Test points, checkpoint seed {args.main_ckpt}: mean [95% bootstrap CI over points].")

    # ---------------- T3: paired differences vs V0 and vs linear ----------------
    key = ["dataset", "point", "ckpt_seed"]
    prow = []
    for ref_name in [r for r in ["v0", "linear"] if r in variants]:
        ref = df[df.config == ref_name].set_index(key)
        for v in [x for x in variants if x not in (ref_name, "linear")]:
            cur = df[df.config == v].set_index(key)
            j = cur.join(ref, rsuffix="_ref", how="inner")
            for scope, jj in [("all datasets", j)] + [(DS_NAMES[d], j[j.index.get_level_values("dataset") == d]) for d in datasets]:
                r = {"comparison": f"{NAMES[v]} - {NAMES[ref_name]}", "scope": scope, "n pairs": len(jj)}
                for m, lab in [("r2", "dR^2"), ("gcos", "dgrad cos"), ("grel", "dgrad rel err"), ("path_gcos", "dpath grad cos"), ("wide_gcos", "d2x-wide grad cos")]:
                    if m not in jj:
                        continue
                    d = (jj[m] - jj[m + "_ref"]).to_numpy()
                    lo, hi = boot_ci(d)
                    r[lab] = f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
                    if m == "gcos":
                        r["gcos win rate"] = f"{(d > 0).mean():.0%}"
                        try:
                            r["Wilcoxon p (gcos)"] = f"{stats.wilcoxon(d).pvalue:.1e}"
                        except ValueError:
                            r["Wilcoxon p (gcos)"] = "n/a"
                prow.append(r)
    paired = pd.DataFrame(prow)
    save(paired, "surrogate_paired", floatfmt=".4f",
         note="Per-point paired differences (pooled over checkpoint seeds), mean [95% bootstrap CI]. Positive is better for R^2 and grad cos; negative is better for grad rel err.")

    # ---------------- T4: consistency across ResNet checkpoint seeds ----------------
    srows = []
    for v in variants:
        r = {"surrogate": NAMES[v]}
        for s in sorted(df.ckpt_seed.unique()):
            sub = df[(df.ckpt_seed == s) & (df.config == v)]
            pd_ = sub.groupby("dataset")[["r2", "gcos"]].mean().mean()
            r[f"seed {s} R^2"], r[f"seed {s} grad cos"] = pd_.r2, pd_.gcos
        srows.append(r)
    save(pd.DataFrame(srows), "surrogate_by_seed", note="Macro-average over datasets, per trained ResNet (checkpoint) seed. Point sets differ between seeds when n_points differs.")

    # ---------------- T5: pass rates by dataset ----------------
    prow = []
    for ds in datasets:
        for v in variants:
            sub = main[(main.dataset == ds) & (main.config == v)]
            prow.append({"dataset": DS_NAMES[ds], "surrogate": NAMES[v], "pass gate": sub.gate.mean(), "pass strict gate": sub.strict.mean(),
                         "R^2 < 0.9": (sub.r2 < 0.9).mean(), "grad cos < 0.8": (sub.gcos < 0.8).mean(), "class agree < 0.95": (sub.class_agree < 0.95).mean(),
                         "worst-5% grad cos (mean)": sub.gcos.nsmallest(max(1, len(sub) // 20)).mean(), "min grad cos": sub.gcos.min()})
    save(pd.DataFrame(prow), "surrogate_pass_rates", floatfmt=".3f", note=f"Share of test points passing each threshold (checkpoint seed {args.main_ckpt}).")

    # ---------------- T6: failure analysis: what predicts a hard point? ----------------
    if "linear" in variants:
        lin = main[main.config == "linear"].set_index(["dataset", "point"])
        frows = []
        for v in [x for x in variants if x != "linear"]:
            cur = main[main.config == v].set_index(["dataset", "point"]).join(lin[["r2"]].rename(columns={"r2": "linear_r2"}))
            cur["abs_f0"] = cur.f0.abs()
            for ds in datasets:
                c = cur[cur.index.get_level_values("dataset") == ds]
                r = {"surrogate": NAMES[v], "dataset": DS_NAMES[ds]}
                for pred, lab in [("linear_r2", "linear-fit R^2 (smaller = more nonlinear)"), ("abs_f0", "|target logit at x0|"),
                                  ("target_gnorm_mean", "mean target gradient norm"), ("target_logit_std", "target logit std in cloud")]:
                    r[f"Spearman(grad cos, {lab})"] = stats.spearmanr(c[pred], c.gcos).statistic
                frows.append(r)
        save(pd.DataFrame(frows), "surrogate_failure_correlates", floatfmt=".2f",
             note="Spearman correlation across test points between the surrogate's grad cos and point properties (checkpoint seed "
                  f"{args.main_ckpt}). A negative value with 'target gradient norm' would mean steeper regions are harder.")
        worst = []
        for v in [x for x in variants if x != "linear"]:
            cur = main[main.config == v].set_index(["dataset", "point"])
            w = cur.nsmallest(5, "gcos")
            for (ds, pt), r in w.iterrows():
                worst.append({"surrogate": NAMES[v], "dataset": DS_NAMES[ds], "point": pt, "grad cos": r.gcos, "R^2": r.r2, "logit at x0": r.f0,
                              "target logit std": r.target_logit_std, "linear R^2": lin.loc[(ds, pt), "r2"]})
        save(pd.DataFrame(worst), "surrogate_worst_points", floatfmt=".3f", note="The 5 test points with the lowest grad cos per surrogate (all datasets pooled).")

    # ---------------- T7: cost ----------------
    crow = []
    clean = pd.read_csv(PROJECT_ROOT / "runs" / args.timing_run / "per_point.csv") if args.timing_run else None
    cl_ds = clean.groupby(["config", "dataset"]).train_seconds.mean().groupby("config").mean() if clean is not None else None
    base_t = main[main.config == "v0"].train_seconds.mean() if "v0" in variants else np.nan
    for v in [x for x in variants if x != "linear"]:
        sub = main[main.config == v]
        row = {"surrogate": NAMES[v]}
        if clean is not None:
            row["clean s per fit (idle, 1 worker)"] = cl_ds[v]
            row["clean x V0"] = cl_ds[v] / cl_ds["v0"]
        row.update({"wall s under load (NOT cost)": sub.train_seconds.mean(), "median wall s under load": sub.train_seconds.median(),
                    "mean epochs": sub.epochs_run.mean(),
                    "fits that hit the epoch cap": sub.hit_epoch_cap.mean() if "hit_epoch_cap" in sub else np.nan, "params": int(sub.n_params.iloc[0])})
        crow.append(row)
    save(pd.DataFrame(crow), "surrogate_cost", floatfmt=".2f", note="Training cost per surrogate, one CPU thread per fit, includes the held-out "
         "evaluation of early stopping. 'clean' = separate idle single-worker timing run; 'wall s under load' = the scoring runs, which shared "
         "the machine with other work and were slowed by up to 20x (D49), so do not quote them as cost.")

    # ---------------- figures ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # F1: fidelity bars with CIs per dataset
    fig, axes = plt.subplots(2, len(datasets), figsize=(3.4 * len(datasets), 6.2), squeeze=False)
    for j, ds in enumerate(datasets):
        for i, (m, lab) in enumerate([("gcos", "gradient cosine"), ("r2", "output R$^2$")]):
            ax = axes[i][j]
            for k, v in enumerate(variants):
                sub = main[(main.dataset == ds) & (main.config == v)][m]
                lo, hi = boot_ci(sub)
                ax.bar(k, sub.mean(), color=COLORS[v], yerr=[[sub.mean() - lo], [hi - sub.mean()]], capsize=3)
            lo_lim = min(main[(main.dataset == ds)][m].mean(), 0.0) if False else None
            ax.set_xticks(range(len(variants))); ax.set_xticklabels([v.upper() if v != "linear" else "LIN" for v in variants])
            ax.set_ylabel(lab if j == 0 else ""); ax.set_title(DS_NAMES[ds] if i == 0 else ""); ax.grid(axis="y", alpha=.3)
            vals = [main[(main.dataset == ds) & (main.config == v)][m].mean() for v in variants]
            ax.set_ylim(max(0, min(vals) - 0.08) if min(vals) > 0.3 else min(vals) - 0.05, 1.005)
    fig.suptitle(f"Held-out neighborhood fidelity on test points (ResNet seed {args.main_ckpt}), mean and 95% CI")
    fig.tight_layout(); fig.savefig(FIG / "surrogate_fig1_fidelity_bars.png", dpi=140); plt.close(fig)

    # F2: per-point gcos distributions
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.4 * len(datasets), 3.8), squeeze=False)
    for j, ds in enumerate(datasets):
        ax = axes[0][j]
        data = [main[(main.dataset == ds) & (main.config == v)].gcos.to_numpy() for v in variants]
        bp = ax.boxplot(data, patch_artist=True, showfliers=True, flierprops={"markersize": 2})
        for patch, v in zip(bp["boxes"], variants):
            patch.set_facecolor(COLORS[v])
        ax.set_xticklabels([v.upper() if v != "linear" else "LIN" for v in variants]); ax.set_title(DS_NAMES[ds]); ax.grid(axis="y", alpha=.3)
        ax.set_ylabel("gradient cosine per point" if j == 0 else "")
    fig.tight_layout(); fig.savefig(FIG / "surrogate_fig2_gcos_distribution.png", dpi=140); plt.close(fig)

    # F3: paired scatter V0 vs V1/V2/V3
    others = [v for v in ["v1", "v2", "v3"] if v in variants]
    if "v0" in variants and others:
        fig, axes = plt.subplots(1, len(others), figsize=(4.2 * len(others), 4.0), squeeze=False)
        ref = main[main.config == "v0"].set_index(["dataset", "point"]).gcos
        for j, v in enumerate(others):
            cur = main[main.config == v].set_index(["dataset", "point"]).gcos
            for ds, c in zip(datasets, ["#4c78a8", "#f58518", "#54a24b", "#e45756"]):
                idx = [i for i in ref.index if i[0] == ds]
                axes[0][j].scatter(ref.loc[idx], cur.loc[idx], s=10, alpha=.7, label=DS_NAMES[ds], color=c)
            lim = [min(ref.min(), cur.min()) - .01, 1.005]
            axes[0][j].plot(lim, lim, "k--", lw=1); axes[0][j].set_xlim(lim); axes[0][j].set_ylim(lim)
            axes[0][j].set_xlabel("V0 gradient cosine"); axes[0][j].set_ylabel(f"{v.upper()} gradient cosine"); axes[0][j].grid(alpha=.3)
        axes[0][0].legend(fontsize=7)
        fig.suptitle("Per-test-point gradient cosine: points above the diagonal are better than V0")
        fig.tight_layout(); fig.savefig(FIG / "surrogate_fig3_paired_scatter.png", dpi=140); plt.close(fig)

    # F4: path and wide-neighborhood fidelity
    if "wide_gcos" in main.columns:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        w = 0.8 / len(variants)
        for ax, (m, lab) in zip(axes, [("path_gcos", "grad cos along path x' -> x0"), ("wide_gcos", "grad cos in a 2x wider cloud")]):
            for k, v in enumerate(variants):
                vals = [main[(main.dataset == ds) & (main.config == v)][m].mean() for ds in datasets]
                ax.bar(np.arange(len(datasets)) + k * w, vals, w, label=NAMES[v], color=COLORS[v])
            ax.set_xticks(np.arange(len(datasets)) + 0.4 - w / 2); ax.set_xticklabels([DS_NAMES[d] for d in datasets])
            ax.set_ylabel(lab); ax.grid(axis="y", alpha=.3)
        axes[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(1.1, -0.1), ncol=5)
        fig.suptitle("Robustness: fidelity away from the training cloud (never trained on)")
        fig.tight_layout(); fig.savefig(FIG / "surrogate_fig4_path_wide.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    # F5: difficulty (linear R^2) vs gradient cosine
    if "linear" in variants:
        lin = main[main.config == "linear"].set_index(["dataset", "point"]).r2
        fig, axes = plt.subplots(1, len(datasets), figsize=(3.4 * len(datasets), 3.6), squeeze=False)
        for j, ds in enumerate(datasets):
            for v in [x for x in variants if x != "linear"]:
                c = main[(main.dataset == ds) & (main.config == v)].set_index(["dataset", "point"]).gcos
                axes[0][j].scatter(lin.loc[c.index].clip(lower=-0.5), c, s=8, alpha=.6, color=COLORS[v], label=v.upper())
            axes[0][j].set_xlabel("linear-fit R$^2$ (point difficulty)"); axes[0][j].set_title(DS_NAMES[ds]); axes[0][j].grid(alpha=.3)
            axes[0][j].set_ylabel("gradient cosine" if j == 0 else "")
        axes[0][0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(FIG / "surrogate_fig5_difficulty.png", dpi=140); plt.close(fig)

    # F6: cost
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    vs = [x for x in variants if x != "linear"]
    tsrc = (lambda v: cl_ds[v]) if clean is not None else (lambda v: main[main.config == v].train_seconds.mean())
    ax.bar(range(len(vs)), [tsrc(v) for v in vs], color=[COLORS[v] for v in vs])
    ax.set_xticks(range(len(vs))); ax.set_xticklabels([v.upper() for v in vs])
    ax.set_ylabel("training s per surrogate (idle, 1 core)" if clean is not None else "wall s per surrogate (under load)"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "surrogate_fig6_cost.png", dpi=140); plt.close(fig)
    print((TAB / "surrogate_headline.md").read_text())


if __name__ == "__main__":
    main()
