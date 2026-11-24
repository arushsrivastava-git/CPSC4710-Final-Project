"""Find and load the saved per-test-point surrogates (for the interpretability experiments).

Layout written by ``scripts/run_surrogate_ablation.py`` with ``save_models_dir: artifacts/surrogates``::

    artifacts/surrogates/<dataset>/ck<resnet seed>/sigma<sigma>/<variant>/pt<test-split row>.pt

``variant`` is one of ``v0`` (output only), ``v1`` (Sobolev), ``v2`` (cosine gradient), ``v3`` (Sobolev + MMD).
Every file holds one surrogate ``g`` of one target ResNet's positive-class logit around one test point ``x0``.

Example::

    from src.surrogates.store import list_points, load_surrogate_for, load_target_and_point
    pts = list_points("magic", "v1")                      # test-split rows that have a surrogate
    g, ck = load_surrogate_for("magic", pts[0], "v1")      # g(z): (B, d) standardized features -> (B,) logit
    f, x0 = load_target_and_point("magic", pts[0])         # the ResNet being explained and the explained point
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.surrogates.mlp import load_surrogate
from src.utils.repro import PROJECT_ROOT

DEFAULT_ROOT = PROJECT_ROOT / "artifacts" / "surrogates"
TARGET_RUNS = {"breast_cancer": "target_breast_cancer_resnet", "spambase": "target_spambase_resnet",
               "magic": "target_magic_resnet", "covtype_binary": "target_covtype_binary_resnet"}


def surrogate_dir(dataset: str, variant: str, ckpt_seed: int = 0, sigma: float = 0.5, root=None) -> Path:
    return Path(root or DEFAULT_ROOT) / dataset / f"ck{ckpt_seed}" / f"sigma{sigma:g}" / variant


def surrogate_path(dataset: str, point: int, variant: str, ckpt_seed: int = 0, sigma: float = 0.5, root=None) -> Path:
    return surrogate_dir(dataset, variant, ckpt_seed, sigma, root) / f"pt{int(point)}.pt"


def list_points(dataset: str, variant: str = "v0", ckpt_seed: int = 0, sigma: float = 0.5, root=None) -> list[int]:
    """Test-split row indices that have a saved surrogate of this variant, sorted."""
    d = surrogate_dir(dataset, variant, ckpt_seed, sigma, root)
    return sorted(int(p.stem[2:]) for p in d.glob("pt*.pt"))


def load_surrogate_for(dataset: str, point: int, variant: str, ckpt_seed: int = 0, sigma: float = 0.5, root=None):
    """-> ``(model in eval mode, checkpoint dict)``; ``ck["meta"]`` has the dataset, point, target run, seeds, ..."""
    return load_surrogate(surrogate_path(dataset, point, variant, ckpt_seed, sigma, root))


def load_target_and_point(dataset: str, point: int, ckpt_seed: int = 0, split: str = "test"):
    """The trained target ResNet (eval mode) and the standardized point ``x0 = X_<split>[point]`` that a
    surrogate with the same ``(dataset, point, ckpt_seed)`` explains. For labels, feature names or the
    scaler, call ``src.data.datasets.prepare_data`` directly."""
    from src.data.datasets import prepare_data
    from src.models.tab_resnet import load_checkpoint
    from src.utils.repro import load_config

    run = TARGET_RUNS[dataset]
    model, ck = load_checkpoint(PROJECT_ROOT / "runs" / run / f"seed_{ckpt_seed}" / "model.pt")
    t = load_config(PROJECT_ROOT / "runs" / run / "config.yaml")["data"]
    data = prepare_data(t["name"], split_seed=t["split_seed"], val_frac=t["val_frac"], test_frac=t["test_frac"],
                        log1p=t.get("log1p", False), max_samples=t.get("max_samples"))
    X = data.X_test if split == "test" else data.X_val
    return model, np.asarray(X[int(point)])
