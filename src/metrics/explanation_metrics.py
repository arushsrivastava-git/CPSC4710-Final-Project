"""Shared explanation evaluation metrics: mask infidelity, rank/sign agreement, and statistics."""
from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr


def mask_infidelity(f0: float, f_masked: np.ndarray, masks: np.ndarray, attribution: np.ndarray) -> dict[str, float]:
    """Mask-based infidelity (Yeh et al. 2019), raw and optimally rescaled.

    ``masks`` has shape ``(M, d)`` with True where a feature is replaced by baseline.
    """
    df_true = float(f0) - np.asarray(f_masked, dtype=np.float64)
    pred = np.asarray(masks, dtype=np.float64) @ np.asarray(attribution, dtype=np.float64)
    raw = float(np.mean((pred - df_true) ** 2))
    denom = float(pred @ pred)
    beta = float(pred @ df_true / denom) if denom > 1e-12 else 0.0
    opt = float(np.mean((beta * pred - df_true) ** 2))
    return {
        "infidelity": raw,
        "infidelity_opt": opt,
        "scale_beta": beta,
        "effect_var": float(np.var(df_true)),
    }


def agreement_stats(attribution: np.ndarray, reference: np.ndarray, topk: tuple[int, ...] = (3, 5)) -> dict[str, float]:
    """Rank and sign agreement of ``attribution`` against ``reference`` (all per-point)."""
    a = np.abs(attribution)
    b = np.abs(reference)
    sp = float(spearmanr(a, b).statistic)
    kt = float(kendalltau(a, b).statistic)
    out: dict[str, float] = {"spearman": sp, "kendall": kt}
    order_b = np.argsort(-b, kind="stable")
    for k in topk:
        kk = min(k, len(a))
        top_a = set(np.argsort(-a, kind="stable")[:kk].tolist())
        top_b = set(order_b[:kk].tolist())
        out[f"top{k}_overlap"] = len(top_a & top_b) / kk
    top5 = order_b[: min(5, len(a))]
    out["sign_top5"] = float(np.mean(np.sign(attribution[top5]) == np.sign(reference[top5])))
    return out


def input_free_spearman(
    attribution: np.ndarray,
    reference: np.ndarray,
    x0: np.ndarray,
    min_abs_x: float = 0.05,
    attr_is_input_free: bool = False,
    ref_is_input_free: bool = False,
) -> float:
    """Spearman correlation of ``|sensitivity|`` after removing the ``(x0 - 0)`` factor.

    Only features with ``|x0| > min_abs_x`` are kept to avoid dividing by near-zero inputs;
    returns ``nan`` if fewer than 5 features pass that filter.
    """
    ok = np.abs(x0) > min_abs_x
    if int(ok.sum()) < 5:
        return float("nan")
    a = np.abs(attribution[ok] if attr_is_input_free else attribution[ok] / x0[ok])
    b = np.abs(reference[ok] if ref_is_input_free else reference[ok] / x0[ok])
    return float(spearmanr(a, b).statistic)


def bootstrap_ci(
    x: np.ndarray | list[float],
    stat=np.mean,
    n_boot: int = 10000,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """Percentile 95% bootstrap CI over points (NaNs dropped)."""
    arr = np.asarray(x, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    g = np.random.default_rng(0) if rng is None else rng
    idx = g.integers(0, len(arr), size=(n_boot, len(arr)))
    samples = stat(arr[idx], axis=1)
    return float(stat(arr)), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def holm_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
