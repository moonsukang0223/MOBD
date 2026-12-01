"""Finite-difference checks of the autograd engine through the GAT and MOVE losses,
plus a KKT check of the chaos-ElasticNet solver."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mobd.gat import GAT  # noqa: E402
from mobd.move import MOVE  # noqa: E402
from mobd.graph import build_feature_graph  # noqa: E402
from mobd.chaos_en import fit_weighted_en, _sigmoid  # noqa: E402


def _check(loss_fn, params, n_check=8, eps=1e-6, seed=0):
    rng = np.random.default_rng(seed)
    for p in params:
        p.grad = None
    L = loss_fn()
    L.backward()
    worst = 0.0
    for p in params:
        for _ in range(2):
            idx = tuple(rng.integers(s) for s in p.data.shape)
            old = p.data[idx]
            p.data[idx] = old + eps
            lp = float(loss_fn().data)
            p.data[idx] = old - eps
            lm = float(loss_fn().data)
            p.data[idx] = old
            num = (lp - lm) / (2 * eps)
            ana = p.grad[idx]
            worst = max(worst, abs(num - ana) / max(1e-6, abs(num) + abs(ana)))
    return worst


def test_gat_gradients():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(12, 9))
    y = rng.integers(0, 2, 12)
    src, dst = build_feature_graph(X, k=3, min_abs_corr=0.0)
    g = GAT(9, np.repeat([0, 1, 2], 3), src, dst, heads=2, hidden=3, dtype=np.float64)
    g.u.data = rng.normal(size=g.u.data.shape)
    err = _check(lambda: g._loss(X, y), g.params)
    assert err < 1e-4, err


def test_move_gradients():
    rng = np.random.default_rng(2)
    xs = [rng.normal(size=(10, 4)), rng.normal(size=(10, 5))]
    m = MOVE([4, 5], latent=3, hidden=6, dtype=np.float64)
    err = _check(lambda: m._loss(xs, train=False), m.params)
    assert err < 1e-4, err


def test_en_kkt():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(80, 20))
    y = rng.integers(0, 2, 80).astype(float)
    w = 1 + 0.5 * (2 * rng.uniform(size=20) - 1)
    lam, a = 0.05, 0.5
    beta, b = fit_weighted_en(X, y, lam, a, w=w, max_iter=20000, tol=1e-10)
    g = X.T @ (_sigmoid(X @ beta + b) - y) / 80 + lam * (1 - a) * beta
    nz = beta != 0
    assert np.allclose(g[nz], -lam * a * w[nz] * np.sign(beta[nz]), atol=1e-5)
    assert np.all(np.abs(g[~nz]) <= lam * a * w[~nz] + 1e-5)


if __name__ == "__main__":
    test_gat_gradients()
    test_move_gradients()
    test_en_kkt()
    print("all gradient / KKT tests passed")


def test_masked_gat_gradients():
    from mobd.gat import MaskedGAT
    rng = np.random.default_rng(4)
    X = rng.normal(size=(10, 9))
    src, dst = build_feature_graph(X, k=3, min_abs_corr=0.0)
    g = MaskedGAT(9, np.repeat([0, 1, 2], 3), src, dst, heads=2, hidden=3, dtype=np.float64)
    g.s.data = rng.normal(size=g.s.data.shape)
    err = _check(lambda: g._loss(X), g.params)
    assert err < 1e-4, err


if __name__ == "__main__":
    test_masked_gat_gradients()
    print("masked GAT gradient test passed")
