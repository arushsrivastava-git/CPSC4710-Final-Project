"""Compare saved explanations to exhaustive target-model feature selection.

Run from the project root with .venv/bin/python scripts/analyze_exact_subsets.py.
Only seed 0 has archived V0/V1 attribution vectors. All three have paired AUCs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.datasets import prepare_data
from src.metrics.exact_subsets import SubsetGrid
from src.metrics.explanation_metrics import bootstrap_ci
from src.models.tab_resnet import load_checkpoint
from src.utils.repro import PROJECT_ROOT, environment_info, load_config, write_json

RUNS = PROJECT_ROOT / "runs"
REPORT = PROJECT_ROOT / "report"
DATASETS = {"magic": "MAGIC", "covtype_binary": "Covertype"}
METHODS = {"lime_linear@0.5": "LIME-linear", "v0_ig": "V0 IG", "v1_ig": "V1 IG", "ig": "Direct IG"}
METRICS = ["fid_plus", "fid_minus"]
GAP_COLUMNS = ["gap_fid_plus", "gap_fid_minus"]
SEEDS = (0, 1, 2)
# Convert between the optimizer's two maximization objectives and published metrics.
DIRECTION = np.array([1, -1])


def load_attributions(dataset, seed=0):
    run = "baselines" if seed == 0 else f"baselines_seed{seed}"
    with np.load(RUNS / run / "attributions.npz") as base:
        points = base[f"{dataset}/points"]
        vectors = {m: base[f"{dataset}/{m}"] for m in ("lime_linear@0.5", "ig")}
    if seed == 0:
        with np.load(RUNS / "surrogate_explainers/attributions.npz") as surrogate:
            np.testing.assert_array_equal(points, surrogate[f"{dataset}/points"])
            for method in ("v0_ig", "v1_ig"):
                vectors[method] = surrogate[f"{dataset}/{method}"]
    return points, vectors


def verified_target(target, seed, data):
    model, checkpoint = load_checkpoint(target / f"seed_{seed}/model.pt")
    np.testing.assert_array_equal(checkpoint["idx_test"], data.idx_test)
    np.testing.assert_array_equal(checkpoint["feature_names"], data.feature_names)
    np.testing.assert_allclose(checkpoint["scaler_mean"], data.scaler.mean)
    np.testing.assert_allclose(checkpoint["scaler_std"], data.scaler.std)
    return model


def analyze_dataset(dataset, archived):
    target = RUNS / f"target_{dataset}_resnet"
    data = prepare_data(**load_config(target / "config.yaml")["data"])
    grid = SubsetGrid(data.n_features)
    points, vectors = load_attributions(dataset)
    if len(np.unique(points)) != len(points) or points.min() < 0 or points.max() >= len(data.X_test):
        raise ValueError(f"Invalid test point IDs for {dataset}")
    index = pd.MultiIndex.from_product([SEEDS, points, METHODS], names=["seed", "point", "method"])
    saved = archived.loc[archived.dataset == dataset].set_index(index.names)
    if not saved.index.is_unique:
        raise ValueError(f"Duplicate AUCs for {dataset}")
    auc = saved.reindex(index)[["fid_plus_auc", "fid_minus_auc"]].to_numpy()
    if not np.isfinite(auc).all():
        raise ValueError(f"Missing or non-finite AUCs for {dataset}")
    auc = auc.reshape(len(SEEDS), len(points), len(METHODS), 2) * DIRECTION

    bounds, gaps, curves = [], [], []
    for seed_idx, seed in enumerate(SEEDS):
        model = verified_target(target, seed, data)
        for i, point in enumerate(points):
            scores, sign = grid.evaluate(model, data.X_test[point])
            by_size, best_order = grid.bounds(scores)
            bounds.append((dataset, seed, point, *(by_size.mean(axis=0) * DIRECTION),
                           *(best_order * DIRECTION)))
            for j, method in enumerate(METHODS):
                observed = auc[seed_idx, i, j]
                gap = best_order - observed
                if gap.min() < -1e-4:
                    raise ValueError(f"Published AUC exceeds optimum at {dataset}/{seed}/{point}/{method}")
                gaps.append((dataset, seed, point, method, *gap))
                if seed != 0:
                    continue
                a = vectors[method][i]
                original = grid.curve(scores, np.abs(a))
                # The forward batch differs from the original run, so allow float32 roundoff.
                np.testing.assert_allclose(original.mean(axis=0), observed, atol=1e-4, rtol=0)
                support = grid.curve(scores, sign * a)
                for k, (standard, signed, optimum) in enumerate(zip(original, support, by_size), 1):
                    curves.append((dataset, point, method, k, *(optimum * DIRECTION),
                                   *(optimum - standard), *(optimum - signed),
                                   abs(standard[1]), abs(signed[1])))
        print(f"{dataset}, seed {seed}: evaluated {len(points)} × {len(grid.masks)} subsets", flush=True)
    return bounds, gaps, curves


def summarize(gaps, curves):
    # Keep repeated measurements of a test input in the same bootstrap unit.
    rng = np.random.default_rng(4710)
    rows = []
    for dataset in DATASETS:
        subset = gaps[gaps.dataset == dataset]
        paired = subset.groupby(["point", "method"])[METRICS].mean().unstack("method")
        for metric in METRICS:
            for method in METHODS:
                values = paired[metric][method]
                diff = paired[metric]["v1_ig"] - values
                rows.append((dataset, metric, method, len(values), values.mean(),
                             *bootstrap_ci(diff, rng=rng)))
    summary = pd.DataFrame(rows, columns=[
        "dataset", "metric", "method", "n_points", "mean_gap_to_best_order",
        "v1_minus_method_gap", "diff_ci_low", "diff_ci_high",
    ])

    # Check whether better signed sufficiency also preserves the original score.
    diagnostics = []
    for (dataset, method), group in curves.groupby(["dataset", "method"]):
        for metric in GAP_COLUMNS + ["abs_logit_change"]:
            signed = f"signed_{metric}"
            paired = group.groupby("point")[[metric, signed]].mean()
            reduction = paired[metric] - paired[signed]
            diagnostics.append((dataset, method, metric, paired[metric].mean(),
                                paired[signed].mean(), *bootstrap_ci(reduction, rng=rng)))
    return summary, pd.DataFrame(diagnostics, columns=[
        "dataset", "method", "metric", "magnitude_order", "support_order",
        "reduction", "ci_low", "ci_high",
    ])


def plot_curves(means):
    colors = ["#B85012", "#7653A3", "#00786A", "#22466D"]
    styles = ["o-", "^--", "s-", "D--"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7), sharex=True, sharey=True)
    upper = np.ceil(means[GAP_COLUMNS].max().max() * 1.05)
    for row, (dataset, label) in enumerate(DATASETS.items()):
        for col, metric in enumerate(GAP_COLUMNS):
            ax = axes[row, col]
            for (method, name), color, style in zip(METHODS.items(), colors, styles):
                series = means.loc[(dataset, method), metric]
                ax.plot(series.index, series, style, label=name, color=color, lw=1.8, ms=4)
            ax.set_ylim(0, upper)
            ax.set_xticks(means.index.unique("k"))
            ax.grid(axis="y", alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(f"{label}\nMean gap (logits)")
            if row == 0:
                ax.set_title(["Remove top k  ·  fid⁺", "Keep top k  ·  fid⁻"][col], weight="bold")
            else:
                ax.set_xlabel("Number of selected features (k)")
    fig.suptitle("Distance from the best subset at each size", fontsize=16, weight="bold", y=0.98)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.935), ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(REPORT / "figures/exact_subsets.png", dpi=180)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    archived = pd.read_csv(RUNS / "surrogate_explainers_multiseed/per_point.csv")
    bounds, gaps, curves = [], [], []
    for dataset in DATASETS:
        dataset_bounds, dataset_gaps, dataset_curves = analyze_dataset(dataset, archived)
        bounds.extend(dataset_bounds)
        gaps.extend(dataset_gaps)
        curves.extend(dataset_curves)

    bounds = pd.DataFrame(bounds, columns=[
        "dataset", "seed", "point", "subset_fid_plus", "subset_fid_minus",
        "order_fid_plus", "order_fid_minus",
    ])
    gaps = pd.DataFrame(gaps, columns=["dataset", "seed", "point", "method", *METRICS])
    curves = pd.DataFrame(curves, columns=[
        "dataset", "point", "method", "k", "best_fid_plus", "best_fid_minus",
        *GAP_COLUMNS, "signed_gap_fid_plus", "signed_gap_fid_minus",
        "abs_logit_change", "signed_abs_logit_change",
    ])
    summary, diagnostics = summarize(gaps, curves)
    means = curves.drop(columns="point").groupby(["dataset", "method", "k"]).mean()
    out = RUNS / "exact_subsets"
    out.mkdir(exist_ok=True)
    bounds.to_csv(out / "per_point.csv", index=False, float_format="%.8f")
    write_json(environment_info(), out / "environment.json")
    summary.to_csv(REPORT / "tables/exact_subsets.csv", index=False, float_format="%.6f")
    diagnostics.to_csv(REPORT / "tables/exact_subsets_ordering.csv", index=False, float_format="%.6f")
    means.to_csv(REPORT / "tables/exact_subsets_by_k.csv", float_format="%.6f")
    plot_curves(means)


if __name__ == "__main__":
    main()
