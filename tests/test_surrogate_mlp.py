"""Tests for the V0 MLP surrogate (src/surrogates/mlp.py) on a toy teacher with known gradients."""
import numpy as np
import pytest
import torch

from src.surrogates.mlp import (SurrogateConfig, SurrogateMLP, fidelity_metrics, r2_score, row_cosine,
                                surrogate_signals, train_v0)


def toy(Z):
    f = np.sin(Z[:, 0]) + Z[:, 1] ** 2 + 0.5 * Z[:, 0] * Z[:, 2]
    G = np.stack([np.cos(Z[:, 0]) + 0.5 * Z[:, 2], 2 * Z[:, 1], 0.5 * Z[:, 0], np.zeros(len(Z))], 1)
    return f, G


def _data(n=2000, sigma=0.5, seed=0):
    x0 = np.array([0.3, -0.2, 0.5, 0.1])
    Z = x0 + sigma * np.random.default_rng(seed).standard_normal((n, 4))
    return x0, Z


def test_gradient_is_wrt_original_z_including_affine_maps():
    # the module's input/output affine maps must be part of the autograd graph
    x0 = np.array([1.0, 2.0])
    m = SurrogateMLP(2, SurrogateConfig(depth=1, width=8), x0, sigma=0.25, f_mean=3.0, f_std=2.0)
    Z = x0 + 0.1 * np.random.default_rng(0).standard_normal((5, 2))
    _, G = surrogate_signals(m, Z)
    eps = 1e-3
    for j in range(2):
        Zp, Zm = Z.copy(), Z.copy()
        Zp[:, j] += eps; Zm[:, j] -= eps
        fd = (surrogate_signals(m, Zp)[0] - surrogate_signals(m, Zm)[0]) / (2 * eps)
        assert np.allclose(G[:, j], fd, rtol=2e-2, atol=2e-3)


def test_v0_fits_toy_teacher_and_gradients_roughly_match():
    x0, Z = _data()
    f, G = toy(Z)
    cfg = SurrogateConfig(depth=2, width=32, max_epochs=150)
    m, info = train_v0(cfg, x0, 0.5, Z[:1500], f[:1500], Z[1500:1750], f[1500:1750], seed=0)
    g, Gg = surrogate_signals(m, Z[1750:])
    assert r2_score(g, f[1750:]) > 0.98
    assert row_cosine(Gg, G[1750:]).mean() > 0.9
    assert info["n_params"] > 0 and info["best_epoch"] <= info["epochs_run"]


def test_training_is_deterministic():
    x0, Z = _data(800)
    f, _ = toy(Z)
    cfg = SurrogateConfig(depth=2, width=16, max_epochs=10)
    a, _ = train_v0(cfg, x0, 0.5, Z[:600], f[:600], Z[600:], f[600:], seed=3)
    b, _ = train_v0(cfg, x0, 0.5, Z[:600], f[:600], Z[600:], f[600:], seed=3)
    assert np.array_equal(surrogate_signals(a, Z[:20])[0], surrogate_signals(b, Z[:20])[0])


def test_dropout_is_off_in_eval_signals():
    x0, Z = _data(300)
    m = SurrogateMLP(4, SurrogateConfig(dropout=0.5), x0, 0.5, 0.0, 1.0)
    a = surrogate_signals(m, Z)[0]
    assert np.array_equal(a, surrogate_signals(m, Z)[0])


def test_fidelity_metrics_perfect_when_surrogate_equals_teacher():
    x0, Z = _data(500)
    f, G = toy(Z)
    cfg = SurrogateConfig(depth=1, width=4)
    m = SurrogateMLP(4, cfg, x0, 0.5, 0.0, 1.0)
    # use the surrogate's own signals as "the teacher": every fidelity metric must be perfect
    fs, Gs = surrogate_signals(m, Z)
    Zp = np.linspace(0.1, 1, 10)[:, None] * x0[None, :]
    fp, Gp = surrogate_signals(m, Zp)
    f0, G0 = surrogate_signals(m, x0[None, :])
    r = fidelity_metrics(m, x0, float(f0[0]), G0[0], Z, fs, Gs, Zp, fp, Gp)
    assert r["r2"] == pytest.approx(1.0) and r["gcos"] == pytest.approx(1.0)
    assert r["grel"] < 1e-6 and r["x0_err"] < 1e-6 and r["path_gcos"] == pytest.approx(1.0)
    assert r["class_agree"] == 1.0


def test_expand_configs_dedups_default_and_names():
    import sys
    sys.path.insert(0, "scripts")
    from run_surrogate_ablation import expand_configs
    c = expand_configs({"default": {"depth": 3}, "ofat": {"depth": [2, 3, 4]}, "grid": {"width": [8, 16]}})
    assert list(c) == ["default", "depth=2", "depth=4", "width=8", "width=16"]
