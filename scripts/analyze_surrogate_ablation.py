"""Summarize a V0 surrogate ablation run (output of run_surrogate_ablation.py).

Writes into runs/<run>/: summary.csv, summary.md, by_dataset.md, paired_vs_default.md, ablation.png.

Selection rule (fixed in docs/SURROGATE_V0.md section 2 before the runs):
  score = held-out neighborhood gradient cosine (`gcos`), averaged over points within a dataset and
  then equally over datasets. Configs within `--tie` (0.002) of the best score are tied; ties are
  broken by higher mean R^2, then fewer parameters.

Usage: .venv/bin/python scripts/analyze_surrogate_ablation.py --run surrogate_v0_ablation_stage1 [--ref default]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.repro import PROJECT_ROOT  # noqa: E402

METRICS = ["r2", "gcos", "grel", "class_agree", "path_r2", "path_gcos", "path_grel", "x0_err", "gcos_x0"]
CFG_COLS = ["cfg_depth", "cfg_width", "cfg_activation", "cfg_dropout", "cfg_weight_decay", "cfg_lr", "cfg_max_epochs"]


def boot_ci(x: np.ndarray, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", default="default")
    ap.add_argument("--tie", type=float, default=0.002)
    args = ap.parse_args()
    out = PROJECT_ROOT / "runs" / args.run
    df = pd.read_csv(out / "per_point.csv")
    datasets = list(dict.fromkeys(df.dataset))
    order = list(dict.fromkeys(df.config))

    # per (config, dataset): mean over points (and init seeds)
    per_ds = df.groupby(["config", "dataset"])[METRICS + ["train_seconds", "epochs_run", "n_params"]].mean().reset_index()
    agg = per_ds.groupby("config")[METRICS + ["train_seconds", "epochs_run", "n_params"]].mean()
    agg = agg.loc[order]
    for c in CFG_COLS:
        agg[c] = df.groupby("config")[c].first().loc[order]
    # failure counts: points whose held-out R^2 is below 0.9 (pre-registered gate, README 6.1)
    agg["frac_r2_lt_0.9"] = df.assign(f=df.r2 < 0.9).groupby("config")["f"].mean().loc[order]
    agg["frac_gcos_lt_0.8"] = df.assign(f=df.gcos < 0.8).groupby("config")["f"].mean().loc[order]
    for ds in datasets:
        agg[f"gcos[{ds}]"] = per_ds[per_ds.dataset == ds].set_index("config")["gcos"].loc[order]
    best = agg["gcos"].max()
    tied = agg[agg["gcos"] >= best - args.tie].sort_values(["r2", "n_params"], ascending=[False, True])
    winner = tied.index[0]
    agg["tied_with_best"] = agg.index.isin(tied.index)
    agg.to_csv(out / "summary.csv")

    # ---- paired differences vs the reference config (per point, pooled over datasets) ----
    ref = df[df.config == args.ref].set_index(["dataset", "point", "init_seed"])
    prow = []
    for name in order:
        if name == args.ref:
            continue
        cur = df[df.config == name].set_index(["dataset", "point", "init_seed"])
        j = cur.join(ref, rsuffix="_ref", how="inner")
        r = {"config": name}
        for m in ["r2", "gcos", "grel", "path_r2", "path_gcos"]:
            d = (j[m] - j[m + "_ref"]).to_numpy()
            lo, hi = boot_ci(d)
            r[f"d_{m}"], r[f"d_{m}_lo"], r[f"d_{m}_hi"] = d.mean(), lo, hi
        r["time_ratio"] = j["train_seconds"].mean() / j["train_seconds_ref"].mean()
        prow.append(r)
    paired = pd.DataFrame(prow)
    paired.to_csv(out / "paired_vs_default.csv", index=False)

    f = lambda v, p=4: f"{v:.{p}f}"
    md = [f"# {args.run}: summary", "",
          f"{df.groupby('dataset').point.nunique().to_dict()} points per dataset; sigma {sorted(df.sigma.unique())}; "
          f"{df.init_seed.nunique()} init seed(s). Metrics are held-out neighborhood means, averaged over points within a dataset and then "
          "equally over datasets. `path_*` are along the segment x'=0 -> x0. **Selection score = gcos.**", "",
          "| config | depth | width | act | drop | wd | lr | epochs | R^2 | gcos | grad rel err | class agree | path R^2 | path gcos | "
          "R^2<0.9 | gcos<0.8 | params | train s |", "|" + "---|" * 18]
    for name, r in agg.iterrows():
        mark = " **(selected)**" if name == winner else (" (tied)" if r.tied_with_best else "")
        md.append(f"| `{name}`{mark} | {int(r.cfg_depth)} | {int(r.cfg_width)} | {r.cfg_activation} | {r.cfg_dropout:g} | {r.cfg_weight_decay:g} | "
                  f"{r.cfg_lr:g} | {int(r.cfg_max_epochs)} | {f(r.r2)} | {f(r.gcos)} | {f(r.grel)} | {f(r.class_agree)} | {f(r.path_r2, 3)} | "
                  f"{f(r.path_gcos, 3)} | {r['frac_r2_lt_0.9']:.1%} | {r['frac_gcos_lt_0.8']:.1%} | {int(r.n_params)} | {r.train_seconds:.1f} |")
    md += ["", f"Best score {f(best)}; tie band {args.tie}; configs in the band: {', '.join(f'`{t}`' for t in tied.index)}. "
           f"**Selected: `{winner}`** (highest R^2, then fewest parameters, among the tied)."]
    (out / "summary.md").write_text("\n".join(md) + "\n")

    md = [f"# {args.run}: per dataset (gcos / R^2)", "", "| config | " + " | ".join(datasets) + " |", "|---|" + "---|" * len(datasets)]
    for name in order:
        cells = []
        for ds in datasets:
            r = per_ds[(per_ds.config == name) & (per_ds.dataset == ds)].iloc[0]
            cells.append(f"{r.gcos:.3f} / {r.r2:.4f}")
        md.append(f"| `{name}` | " + " | ".join(cells) + " |")
    (out / "by_dataset.md").write_text("\n".join(md) + "\n")

    md = [f"# {args.run}: paired differences vs `{args.ref}`", "",
          "Mean of (config - reference) over all (dataset, point) pairs, 95% bootstrap CI over pairs. Positive = better for R^2/gcos, negative = better for grad rel err.", "",
          "| config | dR^2 [95% CI] | dgcos [95% CI] | dgrad rel err [95% CI] | dpath R^2 | dpath gcos | time x |", "|---|---|---|---|---|---|---|"]
    for _, r in paired.iterrows():
        ci = lambda m, p=4: f"{r[f'd_{m}']:+.{p}f} [{r[f'd_{m}_lo']:+.{p}f}, {r[f'd_{m}_hi']:+.{p}f}]"
        md.append(f"| `{r.config}` | {ci('r2')} | {ci('gcos')} | {ci('grel')} | {r.d_path_r2:+.3f} | {r.d_path_gcos:+.3f} | {r.time_ratio:.2f} |")
    (out / "paired_vs_default.md").write_text("\n".join(md) + "\n")

    # ---- figure: one panel per OFAT factor (only if the run has OFAT-style names) ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    factors = [k for k in ["depth", "width", "activation", "dropout", "weight_decay", "lr", "max_epochs"] if any(n.startswith(k + "=") for n in order)]
    if factors:
        fig, axes = plt.subplots(2, len(factors), figsize=(3.2 * len(factors), 6), squeeze=False)
        for j, fac in enumerate(factors):
            names = [n for n in order if n.startswith(fac + "=")]
            if args.ref in order and agg.loc[args.ref, f"cfg_{fac}"] not in [agg.loc[n, f"cfg_{fac}"] for n in names]:
                names = [args.ref] + names
            labels = [str(agg.loc[n, f"cfg_{fac}"]) for n in names]
            for i, (m, lab) in enumerate([("gcos", "gradient cosine"), ("r2", "output R$^2$")]):
                ax = axes[i][j]
                for ds in datasets:
                    ax.plot(labels, [per_ds[(per_ds.config == n) & (per_ds.dataset == ds)][m].iloc[0] for n in names], marker="o", label=ds)
                ax.set_title(fac if i == 0 else ""); ax.set_ylabel(lab if j == 0 else ""); ax.grid(alpha=.3)
                ax.tick_params(axis="x", labelrotation=45)
        axes[0][0].legend(fontsize=7)
        fig.suptitle(f"{args.run}: one-factor-at-a-time (held-out neighborhood fidelity)")
        fig.tight_layout(); fig.savefig(out / "ablation.png", dpi=140)
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
