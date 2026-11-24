import numpy as np

from src.surrogates.mlp import SurrogateConfig, SurrogateMLP, save_surrogate, surrogate_signals
from src.surrogates.store import list_points, load_surrogate_for, surrogate_path


def test_store_roundtrip_and_listing(tmp_path):
    x0 = np.array([0.1, 0.2, 0.3])
    for pt in (12, 3):
        m = SurrogateMLP(3, SurrogateConfig(depth=1, width=4, variant="v1", lam=1.0), x0, 0.5, 0.0, 1.0)
        p = surrogate_path("toy", pt, "v1", 0, 0.5, root=tmp_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        save_surrogate(p, m, SurrogateConfig(depth=1, width=4, variant="v1", lam=1.0), meta={"point_index": pt})
    assert list_points("toy", "v1", root=tmp_path) == [3, 12]
    assert list_points("toy", "v2", root=tmp_path) == []
    g, ck = load_surrogate_for("toy", 12, "v1", root=tmp_path)
    assert ck["meta"]["point_index"] == 12
    Z = x0 + 0.1 * np.random.default_rng(0).standard_normal((5, 3))
    out, G = surrogate_signals(g, Z)
    assert out.shape == (5,) and G.shape == (5, 3)
