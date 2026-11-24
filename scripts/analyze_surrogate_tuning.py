"""Summarize a V1/V2/V3 tuning run and apply the pre-registered selection rule (docs/SURROGATE_V1_V3.md section 2).

For every gradient-aware variant (v1, v2, v3) present in the run:
  eligible  = mean R^2 >= (mean R^2 of the reference config) - r2_tol
  score     = mean gcos over points within a dataset, then equally over datasets
  tied      = eligible configs within `tie` of the best eligible score
  winner    = tied config with the highest R^2, then the shortest training time
Writes into runs/<run>/: summary.csv, summary.md, by_dataset.md, paired_vs_ref.md/.csv, tuning.png.

Usage: .venv/bin/python scripts/analyze_surrogate_tuning.py --run surrogate_tune_stage1 [--ref v0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.repro import PROJECT_ROOT  # noqa: E402

METRICS = ["r2", "gcos", "grel", "class_agree", "path_r2", "path_gcos", "x0_err", "gcos_x0", "wide_r2", "wide_gcos"]
EXTRA = ["train_seconds", "epochs_run", "n_params", "hit_epoch_cap"]


def boot_ci(x: np.ndarray, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(rng.choice(x, size=(n, len(x)), replace=True).mean(1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", default="v0")
    ap.add_argument("--tie", type=float, default=0.002)
    ap.add_argument("--r2_tol", type=float, default=0.002)
    ap.add_argument("--include", nargs="*", default=[], help="carry over configs from another run: <run>:<cfg>,<cfg> "
                    "(same points/seeds, so results are identical to re-running); restricted to this run's points")
    args = ap.parse_args()
    out = PROJECT_ROOT / "runs" / args.run
    df = pd.read_csv(out / "per_point.csv")
    for spec in args.include:
        run, names = spec.split(":")
        other = pd.read_csv(PROJECT_ROOT / "runs" / run / "per_point.csv")
        other = other[other.config.isin(names.split(","))]
        mine = df[["dataset", "point", "sigma", "ckpt_seed"]].drop_duplicates()
        other = other.merge(mine, on=["dataset", "point", "sigma", "ckpt_seed"], how="inner")
        other = other[~other.config.isin(df.config.unique())]
        df = pd.concat([df, other], ignore_index=True)
    datasets = list(dict.fromkeys(df.dataset))
    order = list(dict.fromkeys(df.config))
    cols = [m for m in METRICS + EXTRA if m in df.columns]
    per_ds = df.groupby(["config", "dataset"])[cols].mean().reset_index()
    agg = per_ds.groupby("config")[cols].mean().loc[order]
    first = df.groupby("config")[["cfg_variant", "cfg_lam", "cfg_mu", "cfg_lr", "cfg_max_epochs", "cfg_depth", "cfg_width"]].first().loc[order]
    agg = agg.join(first)
    agg["frac_r2_lt_0.9"] = df.assign(f=df.r2 < 0.9).groupby("config")["f"].mean().loc[order]
    agg["frac_gcos_lt_0.8"] = df.assign(f=df.gcos < 0.8).groupby("config")["f"].mean().loc[order]
    for ds in datasets:
        agg[f"gcos[{ds}]"] = per_ds[per_ds.dataset == ds].set_index("config")["gcos"].loc[order]

    ref_r2 = agg.loc[args.ref, "r2"] if args.ref in agg.index else np.nan
    agg["eligible"] = (agg["r2"] >= ref_r2 - args.r2_tol) & agg["cfg_variant"].isin(["v1", "v2", "v3"])
    winners, tied_all = {}, set()
    for var in ["v1", "v2", "v3"]:
        sub = agg[(agg.cfg_variant == var) & agg.eligible]
        if sub.empty:
            continue
        best = sub["gcos"].max()
        tied = sub[sub["gcos"] >= best - args.tie].sort_values(["r2", "train_seconds"], ascending=[False, True])
        winners[var] = tied.index[0]
        tied_all |= set(tied.index)
    agg["tied_with_best"] = agg.index.isin(tied_all)
    agg.to_csv(out / "summary.csv")

    # paired differences vs reference (per point, pooled over datasets)
    key = ["dataset", "point", "init_seed"]
    prow = []
    if args.ref in order:
        ref = df[df.config == args.ref].set_index(key)
        for name in order:
            if name == args.ref or name == "linear":
                continue
            j = df[df.config == name].set_index(key).join(ref, rsuffix="_ref", how="inner")
            r = {"config": name}
            for m in ["r2", "gcos", "grel", "path_r2", "path_gcos"] + (["wide_gcos"] if "wide_gcos" in df.columns else []):
                d = (j[m] - j[m + "_ref"]).to_numpy()
                lo, hi = boot_ci(d)
                r[f"d_{m}"], r[f"d_{m}_lo"], r[f"d_{m}_hi"] = d.mean(), lo, hi
            r["time_ratio"] = j["train_seconds"].mean() / j["train_seconds_ref"].mean()
            prow.append(r)
    paired = pd.DataFrame(prow)
    paired.to_csv(out / "paired_vs_ref.csv", index=False)

    f = lambda v, p=4: f"{v:.{p}f}"
    md = [f"# {args.run}: summary", "",
          f"{df.groupby('dataset').point.nunique().to_dict()} points per dataset, sigma {sorted(df.sigma.unique())}, checkpoint seed(s) "
          f"{sorted(df.ckpt_seed.unique())}. Means over points within a dataset, then equally over datasets. Reference `{args.ref}` "
          f"has R^2 {f(ref_r2)}. **Selection: score = gcos among configs with R^2 >= ref - {args.r2_tol}; ties within {args.tie}.** "
          "`wide_*` = held-out samples from a 2x wider cloud (not used for selection); `cap` = share of fits that hit the epoch cap.", "",
          "| config | variant | lam | mu | lr | max ep | R^2 | gcos | grad rel err | class agree | path gcos | wide R^2 | wide gcos | "
          "R^2<0.9 | gcos<0.8 | cap | epochs | train s | eligible |", "|" + "---|" * 19]
    for name, r in agg.iterrows():
        mark = f" **(selected)**" if name in winners.values() else (" (tied)" if r.tied_with_best else "")
        var = r.cfg_variant
        md.append(f"| `{name}`{mark} | {var} | {r.cfg_lam:g} | {r.cfg_mu:g} | {r.cfg_lr:g} | {'-' if pd.isna(r.cfg_max_epochs) else int(r.cfg_max_epochs)} | {f(r.r2)} | {f(r.gcos)} | "
                  f"{f(r.grel)} | {f(r.class_agree)} | {f(r.path_gcos, 3)} | {f(r.get('wide_r2', np.nan), 3)} | {f(r.get('wide_gcos', np.nan), 3)} | "
                  f"{r['frac_r2_lt_0.9']:.1%} | {r['frac_gcos_lt_0.8']:.1%} | {'-' if pd.isna(r.get('hit_epoch_cap', np.nan)) else format(r.get('hit_epoch_cap'), '.0%')} | {'-' if pd.isna(r.epochs_run) else format(r.epochs_run, '.0f')} | "
                  f"{r.train_seconds:.1f} | {'yes' if r.eligible else ('-' if var not in ('v1', 'v2', 'v3') else 'NO')} |")
    md += [""] + [f"**Selected {v}: `{n}`** (gcos {f(agg.loc[n, 'gcos'])}, R^2 {f(agg.loc[n, 'r2'])})" for v, n in winners.items()]
    (out / "summary.md").write_text("\n".join(md) + "\n")

    md = [f"# {args.run}: per dataset (gcos / R^2)", "", "| config | " + " | ".join(datasets) + " |", "|---|" + "---|" * len(datasets)]
    for name in order:
        cells = []
        for ds in datasets:
            r = per_ds[(per_ds.config == name) & (per_ds.dataset == ds)].iloc[0]
            cells.append(f"{r.gcos:.3f} / {r.r2:.4f}")
        md.append(f"| `{name}` | " + " | ".join(cells) + " |")
    (out / "by_dataset.md").write_text("\n".join(md) + "\n")

    if len(paired):
        md = [f"# {args.run}: paired differences vs `{args.ref}`", "",
              "Mean of (config - reference) over all (dataset, point) pairs, 95% bootstrap CI over pairs. Positive is better for R^2/gcos; "
              "negative is better for grad rel err.", "",
              "| config | dR^2 [95% CI] | dgcos [95% CI] | dgrad rel err [95% CI] | dpath gcos | dwide gcos | time x |", "|---|---|---|---|---|---|---|"]
        for _, r in paired.iterrows():
            ci = lambda m, p=4: f"{r[f'd_{m}']:+.{p}f} [{r[f'd_{m}_lo']:+.{p}f}, {r[f'd_{m}_hi']:+.{p}f}]"
            wide = f"{r['d_wide_gcos']:+.4f}" if "d_wide_gcos" in r else "n/a"
            md.append(f"| `{r.config}` | {ci('r2')} | {ci('gcos')} | {ci('grel')} | {r.d_path_gcos:+.3f} | {wide} | {r.time_ratio:.2f} |")
        (out / "paired_vs_ref.md").write_text("\n".join(md) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vars_present = [v for v in ["v1", "v2", "v3"] if (agg.cfg_variant == v).any()]
    if vars_present:
        fig, axes = plt.subplots(2, len(vars_present), figsize=(4.6 * len(vars_present), 6.4), squeeze=False)
        for j, var in enumerate(vars_present):
            sub = agg[agg.cfg_variant == var]
            xcol = "cfg_mu" if var == "v3" else "cfg_lam"
            for i, (m, lab) in enumerate([("gcos", "gradient cosine"), ("r2", "output R$^2$")]):
                ax = axes[i][j]
                for (lr, ep), g in sub.groupby(["cfg_lr", "cfg_max_epochs"]):
                    g = g.sort_values(xcol)
                    ax.plot(g[xcol], g[m], marker="o", label=f"lr {lr:g}, {int(ep)} ep")
                if args.ref in agg.index:
                    ax.axhline(agg.loc[args.ref, m], color="k", ls="--", lw=1, label=args.ref)
                ax.set_xscale("log"); ax.grid(alpha=.3)
                ax.set_xlabel("mu (MMD weight)" if var == "v3" else "lambda (gradient weight)")
                ax.set_ylabel(lab); ax.set_title(var.upper() if i == 0 else "")
            axes[0][j].legend(fontsize=7)
        fig.suptitle(f"{args.run}: held-out neighborhood fidelity (mean over datasets)")
        fig.tight_layout(); fig.savefig(out / "tuning.png", dpi=140)
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
