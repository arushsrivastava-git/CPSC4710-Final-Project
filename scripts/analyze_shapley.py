"""Exact Baseline Shapley and absolute sufficiency on the two ten-feature datasets.

Run .venv/bin/python scripts/analyze_shapley.py from the repository root.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_exact_subsets import (
    DATASETS, METHODS, REPORT, RUNS, SEEDS, load_attributions, verified_target,
)
from src.data.datasets import prepare_data
from src.explainers.shapley import exact_shapley
from src.metrics.exact_subsets import SubsetGrid
from src.metrics.explanation_metrics import bootstrap_ci, mask_infidelity
from src.metrics.faithfulness import absolute_sufficiency_error
from src.utils.repro import environment_info, load_config, write_json

LABELS = {**METHODS, "shapley": "Exact Shapley"}
SHARED = ["fid_plus_auc", "fid_minus_auc", "infidelity"]
VECTOR_METRICS = ["absolute_error", "gap_to_best_order", "overshoot_rate", "all_mask_infidelity"]
KEYS = ["dataset", "seed", "point", "method"]


def evaluate_point(grid, logits, vectors, point):
    """Score all rankings against one target batch. Mask IDs encode retained features."""
    scores, _ = grid.scores_from_logits(logits)
    errors = absolute_sufficiency_error(-scores[:, 1])
    # bounds maximizes its input, so negate the error for minimization.
    by_size, best_order = grid.bounds(-errors)
    phi = exact_shapley(logits)
    np.testing.assert_allclose(phi.sum(), logits[-1] - logits[0], atol=1e-10, rtol=0)

    # Recreate run_multiseed_explainers.py's 256 removal masks for paired comparisons.
    rng = np.random.default_rng([0, int(point), 7])
    removed = rng.random((256, grid.d)) < 0.5
    sampled_logits = logits[(~removed) @ grid.bits]
    metrics = []
    curves = {"best_subset": -by_size}
    for method, attribution in {**vectors, "shapley": phi}.items():
        priority = np.abs(attribution)
        signed = grid.curve(scores, priority)
        curve = grid.curve(errors, priority)
        curves[method] = curve
        metrics.append({
            "method": method,
            "fid_plus_auc": signed[:, 0].mean(),
            "fid_minus_auc": -signed[:, 1].mean(),
            "absolute_error": curve.mean(),
            "best_order_error": -best_order,
            "gap_to_best_order": curve.mean() + best_order,
            "overshoot_rate": np.mean(signed[:, 1] > 0),
            "infidelity": mask_infidelity(logits[-1], sampled_logits, removed, attribution)["infidelity"],
            "all_mask_infidelity": mask_infidelity(
                logits[-1], logits, ~grid.masks, attribution
            )["infidelity"],
        })
    return phi, metrics, curves


def analyze_dataset(dataset):
    target = RUNS / f"target_{dataset}_resnet"
    data = prepare_data(**load_config(target / "config.yaml")["data"])
    grid = SubsetGrid(data.n_features)
    rows, attributions, by_k = [], [], []
    reference_points, reference_vectors = load_attributions(dataset)
    if len(np.unique(reference_points)) != len(reference_points):
        raise ValueError(f"Duplicate test point IDs for {dataset}")
    if reference_points.min() < 0 or reference_points.max() >= len(data.X_test):
        raise ValueError(f"Invalid test point IDs for {dataset}")

    for seed in SEEDS:
        model = verified_target(target, seed, data)
        vectors = reference_vectors
        if seed != 0:
            points, vectors = load_attributions(dataset, seed)
            np.testing.assert_array_equal(points, reference_points)
        for i, point in enumerate(reference_points):
            logits = grid.logits(model, data.X_test[point])
            inputs = {method: values[i] for method, values in vectors.items()}
            phi, metrics, curves = evaluate_point(grid, logits, inputs, point)
            key = {"dataset": dataset, "seed": seed, "point": point}
            rows.extend({**key, **record} for record in metrics)
            attributions.append({**key, "full_minus_empty": logits[-1] - logits[0],
                                 **{f"phi_{j}": value for j, value in enumerate(phi)}})
            if seed == 0:
                for method, curve in curves.items():
                    for k, error in enumerate(curve, 1):
                        by_k.append((dataset, method, k, error))
        print(f"{dataset}, seed {seed}: {len(reference_points)} inputs", flush=True)
    return rows, attributions, by_k


def matched_scores(measured):
    """Verify the available vectors and add archived V0/V1 scores for seeds 1 and 2."""
    saved = pd.read_csv(RUNS / "surrogate_explainers_multiseed/per_point.csv")
    saved = saved[saved.method.isin(METHODS) & saved.dataset.isin(DATASETS)]
    saved = saved.set_index(KEYS)[SHARED]
    available = measured.set_index(KEYS)
    if not saved.index.is_unique or not available.index.is_unique:
        raise ValueError("Duplicate dataset, seed, point and method combination")
    original = available[available.index.get_level_values("method") != "shapley"]
    np.testing.assert_allclose(original[SHARED], saved.loc[original.index], atol=1e-4, rtol=1e-5)
    shapley = available.xs("shapley", level="method", drop_level=False)[SHARED]
    combined = pd.concat([saved, shapley]).reset_index()
    for dataset in DATASETS:
        points = measured.loc[measured.dataset == dataset, "point"].unique()
        expected = pd.MultiIndex.from_product([SEEDS, points, LABELS], names=KEYS[1:])
        actual = combined.loc[combined.dataset == dataset].set_index(KEYS[1:])
        if not actual.index.sort_values().equals(expected.sort_values()):
            raise ValueError(f"Unpaired archived scores for {dataset}")
    return combined


def summarize(measured, matched):
    """Bootstrap paired differences across inputs after averaging repeated seeds."""
    rows = []
    scopes = [
        ("seed0", measured[measured.seed == 0], SHARED + VECTOR_METRICS),
        ("three_seeds", matched, SHARED),
        ("three_seeds", measured[measured.method.isin(["ig", "lime_linear@0.5", "shapley"])],
         VECTOR_METRICS),
    ]
    for scope, frame, metrics in scopes:
        for dataset, group in frame.groupby("dataset"):
            for metric in metrics:
                paired = group.pivot(index=["point", "seed"], columns="method", values=metric)
                if not np.isfinite(paired.to_numpy()).all():
                    raise ValueError(f"Incomplete {dataset} {metric} pairs")
                means = paired.groupby(level="point").mean()
                for method, values in means.items():
                    row = dict(scope=scope, dataset=dataset, metric=metric, method=method,
                               n_points=len(means), mean=values.mean())
                    for reference in ("shapley", "v1_ig"):
                        if reference in means and reference != method:
                            diff = means[reference] - values
                            # Reuse identical point draws for both directions of a contrast.
                            estimate, low, high = bootstrap_ci(diff, rng=np.random.default_rng(4710))
                            row[f"{reference}_minus_method"] = estimate
                            row[f"{reference}_low"] = low
                            row[f"{reference}_high"] = high
                    rows.append(row)
    return pd.DataFrame(rows)


def plot_errors(curves):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    labels = {**LABELS, "best_subset": "Best subset at each k"}
    styles = ["o-", "^--", "s-", "D--", "P-", "x:"]
    colors = ["#B85012", "#7653A3", "#00786A", "#22466D", "#BE2760", "#50565B"]
    for ax, (dataset, name) in zip(axes, DATASETS.items()):
        for (method, label), style, color in zip(labels.items(), styles, colors):
            values = curves.loc[(dataset, method), "absolute_error"]
            ax.plot(values.index, values, style, color=color, label=label, ms=4, lw=1.8)
        ax.set_title(name, weight="bold")
        ax.set_xlabel("Features retained (k)")
        ax.set_xticks(curves.index.unique("k"))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Mean absolute logit change")
    fig.suptitle("How closely do the top features preserve the original score?", weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 0.98))
    fig.savefig(REPORT / "figures/shapley_sufficiency.png", dpi=180)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    rows, vectors, by_k = [], [], []
    for dataset in DATASETS:
        metrics, attributions, curves = analyze_dataset(dataset)
        rows.extend(metrics)
        vectors.extend(attributions)
        by_k.extend(curves)
    measured = pd.DataFrame(rows)
    summary = summarize(measured, matched_scores(measured))
    errors = pd.DataFrame(by_k, columns=["dataset", "method", "k", "absolute_error"])
    means = errors.groupby(["dataset", "method", "k"]).mean()
    out = RUNS / "shapley"
    out.mkdir(exist_ok=True)
    measured.to_csv(out / "per_point.csv", index=False, float_format="%.9g")
    pd.DataFrame(vectors).to_csv(out / "attributions.csv", index=False, float_format="%.16g")
    write_json(environment_info(), out / "environment.json")
    summary.to_csv(REPORT / "tables/shapley_summary.csv", index=False, float_format="%.7f")
    means.to_csv(REPORT / "tables/shapley_by_k.csv", float_format="%.7f")
    plot_errors(means)


if __name__ == "__main__":
    main()
