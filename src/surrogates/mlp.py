"""Nonlinear (MLP) surrogate, variant V0: output distillation on a Gaussian neighborhood.

The surrogate ``g`` is fit per test point ``x0`` to the target's positive-class logit ``f`` on
neighborhood samples ``z = x0 + sigma * eps``. V0 uses only ``(z, f(z))``; the target's input
gradients are NOT used for training (that is V1/V2, Sobolev training), they are only used here
to *measure* how well ``grad g`` matches ``grad f`` on held-out samples.

Design choices (docs/DESIGN_DECISIONS.md, D34 to D40):
* inputs are re-expressed as ``u = (z - x0) / sigma`` (so every neighborhood looks like N(0, I)
  to the network regardless of dataset and sigma), and outputs are standardized with the
  training-set mean/std of ``f``. Both are fixed affine maps inside the module, so ``grad g``
  w.r.t. ``z`` (what explainers use) is exact and in the original standardized-feature units.
* smooth activations by default (softplus / GELU / tanh); ReLU is included only as a contrast.
* AdamW, mini-batch, ReduceLROnPlateau, early stopping on a held-out slice of the neighborhood,
  best weights restored.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

ACTIVATIONS = {
    "softplus": nn.Softplus,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "relu": nn.ReLU,
}


@dataclass
class SurrogateConfig:
    depth: int = 3              # number of hidden layers
    width: int = 64             # units per hidden layer
    activation: str = "softplus"
    dropout: float = 0.0
    weight_decay: float = 1e-4  # AdamW decoupled weight decay
    lr: float = 3e-3
    batch_size: int = 256
    max_epochs: int = 300
    patience: int = 30          # early-stopping patience (epochs) on held-out neighborhood MSE
    lr_patience: int = 10       # ReduceLROnPlateau patience
    lr_factor: float = 0.5
    variant: str = "v0"         # v0 output only | v1 Sobolev | v2 cosine gradient | v3 Sobolev + MMD(probabilities)
    lam: float = 0.0            # weight of the gradient term (v1, v2, v3)
    mu: float = 0.0             # weight of the MMD distribution term (v3)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class SurrogateMLP(nn.Module):
    """``(B, d) -> (B,)`` MLP with fixed input/output affine maps (see module docstring)."""

    def __init__(self, d: int, cfg: SurrogateConfig, x0: np.ndarray, sigma: float, f_mean: float, f_std: float):
        super().__init__()
        self.register_buffer("x0", torch.as_tensor(x0, dtype=torch.float32))
        self.sigma = float(sigma)
        self.f_mean, self.f_std = float(f_mean), float(f_std)
        layers, h = [], d
        for _ in range(cfg.depth):
            layers += [nn.Linear(h, cfg.width), ACTIVATIONS[cfg.activation]()]
            if cfg.dropout > 0:
                layers.append(nn.Dropout(cfg.dropout))
            h = cfg.width
        layers.append(nn.Linear(h, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        u = (z - self.x0) / self.sigma
        return self.net(u).squeeze(-1) * self.f_std + self.f_mean


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def train_v0(cfg: SurrogateConfig, x0: np.ndarray, sigma: float, Ztr, ftr, Zva, fva, seed: int = 0):
    """Fit a V0 surrogate. Returns ``(model_in_eval_mode, info)``.

    ``Ztr/ftr`` are the training neighborhood samples and target logits; ``Zva/fva`` the held-out
    slice used only for early stopping and LR scheduling.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    d = Ztr.shape[1]
    f_mean, f_std = float(np.mean(ftr)), float(max(np.std(ftr), 1e-8))
    model = SurrogateMLP(d, cfg, x0, sigma, f_mean, f_std)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=cfg.lr_factor, patience=cfg.lr_patience)
    Zt = torch.as_tensor(Ztr, dtype=torch.float32)
    ft = torch.as_tensor((ftr - f_mean) / f_std, dtype=torch.float32)
    Zv = torch.as_tensor(Zva, dtype=torch.float32)
    fv = torch.as_tensor((fva - f_mean) / f_std, dtype=torch.float32)

    best, best_state, best_epoch, bad = float("inf"), None, 0, 0
    t0 = time.time()
    n = len(Zt)
    for epoch in range(cfg.max_epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            pred = (model(Zt[idx]) - f_mean) / f_std
            loss = torch.mean((pred - ft[idx]) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(torch.mean(((model(Zv) - f_mean) / f_std - fv) ** 2))
        sched.step(val)
        if val < best - 1e-9:
            best, best_state, best_epoch, bad = val, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    info = {"best_val_mse_std": best, "best_epoch": best_epoch, "epochs_run": epoch + 1,
            "train_seconds": time.time() - t0, "n_params": n_params(model)}
    return model, info


# ---------------------------------------------------------------------------------------------
# V1 / V2 / V3 losses (docs/SURROGATE_V1_V3.md section 1)
# ---------------------------------------------------------------------------------------------
VARIANTS = ("v0", "v1", "v2", "v3")
MMD_BANDWIDTHS = (0.05, 0.1, 0.2, 0.5)


def mmd2(a: torch.Tensor, b: torch.Tensor, bandwidths=MMD_BANDWIDTHS) -> torch.Tensor:
    """Biased (V-statistic) MMD^2 between 1-D samples ``a`` and ``b`` (both ``(n,)``), Gaussian kernel mixture.

    The biased estimator is exactly 0 when ``a == b`` and never negative, which keeps the loss well-posed
    (the unbiased one can be slightly negative and is not 0 for identical samples).
    """
    n = a.shape[0]
    both = torch.cat([a, b])
    d2 = (both[:, None] - both[None, :]) ** 2          # one pairwise matrix for all three kernel blocks
    K = sum(torch.exp(-d2 / (2 * h * h)) for h in bandwidths) / len(bandwidths)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2.0 * K[:n, n:].mean()


def surrogate_loss(cfg: SurrogateConfig, g_raw, f_raw, f_hat, Gg, Gf, f_mean: float, f_std: float, grad_energy: float):
    """Composite loss of variant ``cfg.variant`` on a batch.

    ``g_raw`` / ``f_raw``: surrogate and teacher logits ``(B,)``; ``f_hat``: the teacher logits standardized by
    ``(f_mean, f_std)`` (precomputed in float64 so v0 stays bit-identical to :func:`train_v0`); ``Gg`` / ``Gf``:
    input gradients ``(B, d)`` (``Gg`` may be None for v0); ``grad_energy`` = mean ``||G_f||^2`` over the
    training samples.
    Returns ``(loss, parts)`` with ``parts`` a dict of float terms for logging.
    """
    g_hat = (g_raw - f_mean) / f_std
    l_out = torch.mean((g_hat - f_hat) ** 2)
    parts = {"out": float(l_out.detach())}
    loss = l_out
    if cfg.variant in ("v1", "v3"):
        l_grad = torch.mean(((Gg - Gf) ** 2).sum(1)) / grad_energy
        loss = loss + cfg.lam * l_grad
        parts["grad"] = float(l_grad.detach())
    elif cfg.variant == "v2":
        cos = (Gg * Gf).sum(1) / (Gg.norm(dim=1).clamp_min(1e-12) * Gf.norm(dim=1).clamp_min(1e-12))
        l_cos = torch.mean(1.0 - cos)
        loss = loss + cfg.lam * l_cos
        parts["cos"] = float(l_cos.detach())
    if cfg.variant == "v3" and cfg.mu > 0:
        l_mmd = mmd2(torch.sigmoid(g_raw), torch.sigmoid(f_raw))
        loss = loss + cfg.mu * l_mmd
        parts["mmd"] = float(l_mmd.detach())
    return loss, parts


def _grad_wrt_input(model, z: torch.Tensor, create_graph: bool):
    z = z.clone().requires_grad_(True)
    out = model(z)
    (g,) = torch.autograd.grad(out.sum(), z, create_graph=create_graph)
    return out, g


def train_surrogate(cfg: SurrogateConfig, x0: np.ndarray, sigma: float, Ztr, ftr, Gtr, Zva, fva, Gva, seed: int = 0):
    """Fit a surrogate of variant ``cfg.variant`` (v0, v1, v2 or v3). Returns ``(model_in_eval_mode, info)``.

    With ``variant == "v0"`` this performs exactly the operations of :func:`train_v0` (tested to be
    bit-identical), so earlier V0 results stay reproducible. ``Gtr`` / ``Gva`` are the teacher's input
    gradients on the training / early-stopping samples (unused by v0).
    """
    if cfg.variant not in VARIANTS:
        raise ValueError(f"unknown variant {cfg.variant!r}")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    d = Ztr.shape[1]
    f_mean, f_std = float(np.mean(ftr)), float(max(np.std(ftr), 1e-8))
    grad_energy = float(max(np.mean(np.sum(np.asarray(Gtr) ** 2, axis=1)), 1e-12))
    model = SurrogateMLP(d, cfg, x0, sigma, f_mean, f_std)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=cfg.lr_factor, patience=cfg.lr_patience)
    Zt = torch.as_tensor(Ztr, dtype=torch.float32)
    ft = torch.as_tensor(ftr, dtype=torch.float32)
    ft_hat = torch.as_tensor((ftr - f_mean) / f_std, dtype=torch.float32)
    Gt = torch.as_tensor(Gtr, dtype=torch.float32)
    Zv = torch.as_tensor(Zva, dtype=torch.float32)
    fv = torch.as_tensor(fva, dtype=torch.float32)
    fv_hat = torch.as_tensor((fva - f_mean) / f_std, dtype=torch.float32)
    Gv = torch.as_tensor(Gva, dtype=torch.float32)
    use_grad = cfg.variant != "v0"

    best, best_state, best_epoch, bad = float("inf"), None, 0, 0
    t0 = time.time()
    n = len(Zt)
    for epoch in range(cfg.max_epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            if use_grad:
                out, Gg = _grad_wrt_input(model, Zt[idx], create_graph=True)
            else:
                out, Gg = model(Zt[idx]), None
            loss, _ = surrogate_loss(cfg, out, ft[idx], ft_hat[idx], Gg, Gt[idx], f_mean, f_std, grad_energy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        if use_grad:
            out_v, Gg_v = _grad_wrt_input(model, Zv, create_graph=False)
            with torch.no_grad():
                val = float(surrogate_loss(cfg, out_v.detach(), fv, fv_hat, Gg_v.detach(), Gv, f_mean, f_std, grad_energy)[0])
        else:
            with torch.no_grad():
                val = float(torch.mean(((model(Zv) - f_mean) / f_std - fv_hat) ** 2))
        sched.step(val)
        if val < best - 1e-9:
            best, best_state, best_epoch, bad = val, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    info = {"best_val_loss": best, "best_epoch": best_epoch, "epochs_run": epoch + 1,
            "hit_epoch_cap": int(epoch + 1 >= cfg.max_epochs and bad < cfg.patience),
            "train_seconds": time.time() - t0, "n_params": n_params(model)}
    return model, info


class LinearTorch(nn.Module):
    """The LIME-style linear surrogate as a torch module, so it is scored with the same metric code."""

    def __init__(self, w: np.ndarray, b: float):
        super().__init__()
        self.register_buffer("w", torch.as_tensor(w, dtype=torch.float32))
        self.register_buffer("b", torch.as_tensor(float(b), dtype=torch.float32))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.w + self.b


def wide_metrics(model, Zw, fw, Gw) -> dict:
    """Output and gradient fidelity on samples from a WIDER neighborhood than the one trained on
    (extrapolation / robustness check; the surrogate never saw these samples or this radius)."""
    gw, Ggw = surrogate_signals(model, Zw)
    return {"wide_r2": r2_score(gw, fw), "wide_gcos": float(row_cosine(Ggw, Gw).mean()),
            "wide_grel": float(np.linalg.norm(Ggw - Gw, axis=1).mean() / max(np.linalg.norm(Gw, axis=1).mean(), 1e-30))}


def save_surrogate(path, model: SurrogateMLP, cfg: SurrogateConfig, meta: dict | None = None) -> None:
    """Save one surrogate with everything needed to rebuild it (see ``load_surrogate``)."""
    torch.save({"state_dict": model.state_dict(), "cfg": cfg.as_dict(), "d": int(model.net[0].in_features),
                "x0": model.x0.cpu().numpy(), "sigma": model.sigma, "f_mean": model.f_mean, "f_std": model.f_std,
                "meta": meta or {}}, path)


def load_surrogate(path) -> tuple[SurrogateMLP, dict]:
    """Load a saved surrogate -> ``(model in eval mode, checkpoint dict)``.

    ``model(z)`` maps standardized features ``z`` of shape ``(B, d)`` to the surrogate's estimate of the
    target ResNet's positive-class logit ``(B,)``; it is differentiable w.r.t. ``z``.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = SurrogateConfig(**ck["cfg"])
    model = SurrogateMLP(ck["d"], cfg, ck["x0"], ck["sigma"], ck["f_mean"], ck["f_std"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def surrogate_signals(model, Z: np.ndarray, batch: int = 4096):
    """Surrogate outputs and input gradients on ``Z``: float64 arrays ``(n,)`` and ``(n, d)``."""
    model.eval()
    outs, grads = [], []
    for i in range(0, len(Z), batch):
        z = torch.as_tensor(Z[i : i + batch], dtype=torch.float32).requires_grad_(True)
        out = model(z)
        (g,) = torch.autograd.grad(out.sum(), z)
        outs.append(out.detach().numpy())
        grads.append(g.numpy())
    return np.concatenate(outs).astype(np.float64), np.concatenate(grads).astype(np.float64)


def r2_score(pred: np.ndarray, f: np.ndarray) -> float:
    ss_tot = float(((f - f.mean()) ** 2).sum())
    return 1.0 - float(((f - pred) ** 2).sum()) / max(ss_tot, 1e-30)


def row_cosine(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A * B).sum(1) / np.maximum(np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1), 1e-30)


def fidelity_metrics(model, x0: np.ndarray, f0: float, G0: np.ndarray, Zev, fev, Gev, Zpath, fpath, Gpath) -> dict:
    """Stage-1 fidelity metrics (README 6.1) on held-out neighborhood samples and on the straight
    path from the IG reference ``x' = 0`` to ``x0`` (where IG would later query the surrogate).

    * ``r2`` / ``rmse`` / ``class_agree``: output fidelity on held-out neighborhood samples
    * ``gcos`` / ``grel``: mean gradient cosine and relative L2 error
      ``mean ||grad g - grad f|| / mean ||grad f||`` over held-out samples
    * ``x0_err`` / ``gcos_x0``: logit error and gradient cosine exactly at the explained point
    * ``path_*``: the same quantities along the path x' -> x0 (50 points, alpha in (0, 1])
    ``f0``/``G0`` are the target logit and gradient at ``x0``; ``*ev`` / ``*path`` the target's
    signals on the held-out and path samples.
    """
    gev, Gg = surrogate_signals(model, Zev)
    gp, Gp = surrogate_signals(model, Zpath)
    g0, Gs0 = surrogate_signals(model, x0[None, :])
    rel = lambda A, B: float(np.linalg.norm(A - B, axis=1).mean() / max(np.linalg.norm(B, axis=1).mean(), 1e-30))
    return {
        "r2": r2_score(gev, fev),
        "rmse": float(np.sqrt(np.mean((gev - fev) ** 2))),
        "class_agree": float(np.mean((gev > 0) == (fev > 0))),
        "gcos": float(row_cosine(Gg, Gev).mean()),
        "grel": rel(Gg, Gev),
        "x0_err": float(abs(g0[0] - f0)),
        "gcos_x0": float(row_cosine(Gs0, G0[None, :])[0]),
        "path_r2": r2_score(gp, fpath),
        "path_rmse": float(np.sqrt(np.mean((gp - fpath) ** 2))),
        "path_gcos": float(row_cosine(Gp, Gpath).mean()),
        "path_grel": rel(Gp, Gpath),
        "target_logit_std": float(fev.std()),
    }
