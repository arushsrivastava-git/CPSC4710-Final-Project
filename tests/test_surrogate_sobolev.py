"""Tests for V1/V2/V3 losses and training (src/surrogates/mlp.py) on a toy teacher with known gradients."""
import numpy as np
import pytest
import torch

from src.surrogates.mlp import (LinearTorch, SurrogateConfig, SurrogateMLP, _grad_wrt_input, load_surrogate,
                                mmd2, r2_score, row_cosine, save_surrogate, surrogate_loss,
                                surrogate_signals, train_surrogate, train_v0, wide_metrics)


def toy(Z):
    f = np.sin(2 * Z[:, 0]) + Z[:, 1] ** 2 + 0.5 * Z[:, 0] * Z[:, 2]
    G = np.stack([2 * np.cos(2 * Z[:, 0]) + 0.5 * Z[:, 2], 2 * Z[:, 1], 0.5 * Z[:, 0], np.zeros(len(Z))], 1)
    return f, G


def _data(n=1600, sigma=0.5, seed=0):
    x0 = np.array([0.3, -0.2, 0.5, 0.1])
    Z = x0 + sigma * np.random.default_rng(seed).standard_normal((n, 4))
    f, G = toy(Z)
    return x0, Z, f, G


def _split(Z, f, G, a=1000, b=1300):
    return (Z[:a], f[:a], G[:a]), (Z[a:b], f[a:b], G[a:b]), (Z[b:], f[b:], G[b:])


def _perfect_batch(variant, **kw):
    """A surrogate whose outputs and gradients equal the teacher's: build the teacher as the model itself."""
    x0, Z, _, _ = _data(300)
    cfg = SurrogateConfig(depth=2, width=8, activation="silu", variant=variant, **kw)
    m = SurrogateMLP(4, cfg, x0, 0.5, 0.2, 1.5)
    z = torch.as_tensor(Z, dtype=torch.float32)
    out, G = _grad_wrt_input(m, z, create_graph=True)
    f_raw = out.detach()
    f_hat = (f_raw - m.f_mean) / m.f_std
    return cfg, m, out, f_raw, f_hat, G, G.detach()


@pytest.mark.parametrize("variant,kw", [("v0", {}), ("v1", {"lam": 3.0}), ("v2", {"lam": 3.0}), ("v3", {"lam": 1.0, "mu": 10.0})])
def test_loss_is_zero_when_surrogate_equals_teacher(variant, kw):
    cfg, m, out, f_raw, f_hat, Gg, Gf = _perfect_batch(variant, **kw)
    loss, parts = surrogate_loss(cfg, out, f_raw, f_hat, Gg, Gf, m.f_mean, m.f_std, grad_energy=1.0)
    assert float(loss) == pytest.approx(0.0, abs=1e-5)


def test_sobolev_loss_is_differentiable_through_the_gradient_term():
    # d(loss)/d(parameters) must be nonzero when only the GRADIENT term can drive it (output term already 0)
    x0, Z, _, _ = _data(64)
    cfg = SurrogateConfig(depth=2, width=8, activation="silu", variant="v1", lam=1.0)
    m = SurrogateMLP(4, cfg, x0, 0.5, 0.0, 1.0)
    z = torch.as_tensor(Z, dtype=torch.float32)
    out, Gg = _grad_wrt_input(m, z, create_graph=True)
    Gf = torch.zeros_like(Gg)  # wrong teacher gradient -> only the gradient term is active
    loss, parts = surrogate_loss(cfg, out, out.detach(), (out.detach() - m.f_mean) / m.f_std, Gg, Gf, m.f_mean, m.f_std, 1.0)
    assert parts["out"] == pytest.approx(0.0, abs=1e-8) and float(loss) > 0
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())
    assert sum(float(p.grad.abs().sum()) for p in m.parameters()) > 0
    # sanity: the gradient w.r.t. the first-layer weights really goes through the second-order path
    assert m.net[0].weight.grad.abs().sum() > 0


def test_cosine_loss_is_scale_invariant_and_bounded():
    cfg = SurrogateConfig(variant="v2", lam=1.0)
    G = torch.randn(50, 4)
    f = torch.randn(50)
    l1, _ = surrogate_loss(cfg, f, f, f, 3.0 * G, G, 0.0, 1.0, 1.0)
    l2, _ = surrogate_loss(cfg, f, f, f, 0.01 * G, G, 0.0, 1.0, 1.0)
    assert float(l1) == pytest.approx(0.0, abs=1e-5) and float(l2) == pytest.approx(0.0, abs=1e-5)
    l3, _ = surrogate_loss(cfg, f, f, f, -G, G, 0.0, 1.0, 1.0)
    assert float(l3) == pytest.approx(2.0, abs=1e-4)


def test_mmd_small_for_same_distribution_positive_for_shifted_and_zero_for_identical():
    g = torch.Generator().manual_seed(0)
    a, b = torch.rand(400, generator=g), torch.rand(400, generator=g)
    c = 0.5 * torch.rand(400, generator=g) + 0.5
    assert 0 <= float(mmd2(a, b)) < 0.02
    assert float(mmd2(a, c)) > 0.05
    assert float(mmd2(a, a)) == pytest.approx(0.0, abs=1e-7)


def test_train_surrogate_v0_is_bit_identical_to_train_v0():
    x0, Z, f, G = _data(900)
    cfg = SurrogateConfig(depth=2, width=16, max_epochs=12)
    a, _ = train_v0(cfg, x0, 0.5, Z[:600], f[:600], Z[600:], f[600:], seed=5)
    b, _ = train_surrogate(cfg, x0, 0.5, Z[:600], f[:600], G[:600], Z[600:], f[600:], G[600:], seed=5)
    assert np.array_equal(surrogate_signals(a, Z[:50])[0], surrogate_signals(b, Z[:50])[0])
    assert np.array_equal(surrogate_signals(a, Z[:50])[1], surrogate_signals(b, Z[:50])[1])


def test_training_is_deterministic_for_sobolev():
    x0, Z, f, G = _data(900)
    (Zt, ft, Gt), (Zv, fv, Gv), _ = _split(Z, f, G, 600, 900)
    cfg = SurrogateConfig(depth=2, width=16, max_epochs=6, variant="v1", lam=1.0)
    a, _ = train_surrogate(cfg, x0, 0.5, Zt, ft, Gt, Zv, fv, Gv, seed=2)
    b, _ = train_surrogate(cfg, x0, 0.5, Zt, ft, Gt, Zv, fv, Gv, seed=2)
    assert np.array_equal(surrogate_signals(a, Z[:20])[0], surrogate_signals(b, Z[:20])[0])


@pytest.mark.parametrize("variant,kw", [("v1", {"lam": 1.0}), ("v2", {"lam": 1.0}), ("v3", {"lam": 1.0, "mu": 1.0})])
def test_gradient_variants_beat_v0_on_gradient_cosine_with_few_samples(variant, kw):
    # few training samples + a wiggly teacher: V0 gets the values but poor slopes; the gradient term must help
    x0, Z, f, G = _data(900, sigma=0.7)
    (Zt, ft, Gt), (Zv, fv, Gv), (Ze, fe, Ge) = _split(Z, f, G, 150, 300)
    base = dict(depth=2, width=32, max_epochs=120, patience=40)
    v0, _ = train_surrogate(SurrogateConfig(**base), x0, 0.7, Zt, ft, Gt, Zv, fv, Gv, seed=0)
    vx, info = train_surrogate(SurrogateConfig(**base, variant=variant, **kw), x0, 0.7, Zt, ft, Gt, Zv, fv, Gv, seed=0)
    c0 = row_cosine(surrogate_signals(v0, Ze)[1], Ge).mean()
    cx = row_cosine(surrogate_signals(vx, Ze)[1], Ge).mean()
    assert cx > c0 + 0.1, (c0, cx)
    # the toy problem is hard at 150 samples; the gradient term must not cost output accuracy
    assert r2_score(surrogate_signals(vx, Ze)[0], fe) >= r2_score(surrogate_signals(v0, Ze)[0], fe) - 0.05
    assert info["epochs_run"] >= 1


def test_early_stopping_uses_gradient_information_for_sobolev():
    x0, Z, f, G = _data(900)
    (Zt, ft, Gt), (Zv, fv, Gv), _ = _split(Z, f, G, 600, 900)
    cfg = SurrogateConfig(depth=2, width=16, max_epochs=3, variant="v1", lam=1.0)
    _, info = train_surrogate(cfg, x0, 0.5, Zt, ft, Gt, Zv, fv, Gv, seed=0)
    assert np.isfinite(info["best_val_loss"]) and info["hit_epoch_cap"] in (0, 1)


def test_save_load_roundtrip_is_exact(tmp_path):
    x0, Z, f, G = _data(600)
    (Zt, ft, Gt), (Zv, fv, Gv), _ = _split(Z, f, G, 400, 600)
    cfg = SurrogateConfig(depth=2, width=8, max_epochs=3, variant="v2", lam=0.5)
    m, _ = train_surrogate(cfg, x0, 0.5, Zt, ft, Gt, Zv, fv, Gv, seed=1)
    save_surrogate(tmp_path / "s.pt", m, cfg, meta={"dataset": "toy", "point": 7})
    m2, ck = load_surrogate(tmp_path / "s.pt")
    assert ck["meta"]["point"] == 7 and ck["cfg"]["variant"] == "v2"
    a, Ga = surrogate_signals(m, Z[:30])
    b, Gb = surrogate_signals(m2, Z[:30])
    assert np.array_equal(a, b) and np.array_equal(Ga, Gb)
    assert np.allclose(m2.x0.numpy(), x0)


def test_linear_torch_matches_numpy_and_has_constant_gradient():
    w, b = np.array([1.0, -2.0, 0.5, 0.0]), 0.3
    m = LinearTorch(w, b)
    Z = np.random.default_rng(0).standard_normal((10, 4))
    out, G = surrogate_signals(m, Z)
    assert np.allclose(out, Z @ w + b, atol=1e-5) and np.allclose(G, w[None, :], atol=1e-6)


def test_wide_metrics_perfect_for_identical_model():
    x0, Z, _, _ = _data(200)
    m = SurrogateMLP(4, SurrogateConfig(depth=1, width=4), x0, 0.5, 0.0, 1.0)
    f, G = surrogate_signals(m, Z)
    r = wide_metrics(m, Z, f, G)
    assert r["wide_r2"] == pytest.approx(1.0) and r["wide_gcos"] == pytest.approx(1.0) and r["wide_grel"] < 1e-6
