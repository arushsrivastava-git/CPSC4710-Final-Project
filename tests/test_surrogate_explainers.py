import numpy as np
import pytest

from src.explainers.gradient import gradient_times_input, ig_completeness_error, integrated_gradients, smoothgrad
from src.metrics.explanation_metrics import (
    agreement_stats,
    bootstrap_ci,
    holm_adjust,
    input_free_spearman,
    mask_infidelity,
)
from src.surrogates.mlp import SurrogateConfig, SurrogateMLP


def test_surrogate_explainers_completeness_and_shapes():
    rng = np.random.default_rng(7)
    x0 = rng.standard_normal(6)
    g = SurrogateMLP(6, SurrogateConfig(depth=2, width=16, activation="silu", variant="v1"), x0, 0.5, 0.2, 1.5).eval()

    ig = integrated_gradients(g, x0, steps=100)
    sg = smoothgrad(g, x0, n=50, sigma=0.25, seed=0)
    sg_in = smoothgrad(g, x0, n=50, sigma=0.25, times_input=True, seed=0)
    gx = gradient_times_input(g, x0)

    for arr in (ig, sg, sg_in, gx):
        assert arr.shape == (6,)
        assert np.all(np.isfinite(arr))
    assert np.allclose(sg_in, sg * x0)
    assert ig_completeness_error(g, x0, ig) < 1e-3


def test_mask_infidelity_exact_for_linear_model():
    w = np.array([2.0, -1.5, 0.5, 0.0])
    x0 = np.array([1.0, -2.0, 0.5, 3.0])
    att = w * x0
    rng = np.random.default_rng(0)
    masks = rng.random((64, 4)) < 0.5
    f0 = float(w @ x0)
    X_masked = np.where(masks, 0.0, x0[None, :])
    f_masked = X_masked @ w
    res = mask_infidelity(f0, f_masked, masks, att)
    assert res["infidelity"] == pytest.approx(0.0, abs=1e-12)
    assert res["infidelity_opt"] == pytest.approx(0.0, abs=1e-12)
    assert res["scale_beta"] == pytest.approx(1.0, abs=1e-12)


def test_agreement_input_free_and_holm():
    ref = np.array([4.0, -3.0, 2.0, -1.0, 0.5, 0.1])
    x0 = np.array([2.0, 1.0, -1.0, 0.5, 0.5, 0.01])  # last feature filtered out (<0.05)
    ag = agreement_stats(ref, ref, topk=(3, 5))
    assert ag["spearman"] == pytest.approx(1.0)
    assert ag["kendall"] == pytest.approx(1.0)
    assert ag["top3_overlap"] == pytest.approx(1.0)
    assert ag["sign_top5"] == pytest.approx(1.0)
    assert input_free_spearman(ref, ref, x0) == pytest.approx(1.0)
    assert input_free_spearman(ref[:4], ref[:4], x0[:4]) != input_free_spearman(ref[:4], ref[:4], x0[:4])  # nan (<5)

    adj = holm_adjust([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    m, lo, hi = bootstrap_ci(np.arange(20, dtype=float), n_boot=500, rng=np.random.default_rng(1))
    assert lo < m < hi
