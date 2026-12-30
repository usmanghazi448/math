"""Fast checks that need no data download: python -m pytest"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets import DATA_DIR, load
from src.estimators import COMPONENTS, adjusted_interval, estimate_all, simplex_weights


def population(N=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (N, 3))
    return X, 5 + 2 * X[:, 0] + 2 * X[:, 1] ** 2 + rng.uniform(-0.5, 0.5, N)


def test_weights_are_optimal_on_the_simplex():
    rng = np.random.default_rng(1)
    for _ in range(50):
        A = rng.normal(size=(6, 4))
        C = A.T @ A
        w = simplex_weights(C)
        assert w.min() >= 0 and np.isclose(w.sum(), 1)
        other = rng.dirichlet(np.ones(4), 500)
        assert w @ C @ w <= np.einsum("ij,jk,ik->i", other, C, other).min() + 1e-9


def test_weights_with_identical_components():
    w = simplex_weights(np.ones((3, 3)))
    assert w.min() >= 0 and np.isclose(w.sum(), 1)


def test_estimates_are_reproducible_and_reasonable():
    X, y = population()
    a, b = (estimate_all(X, y, 0, 200, 7) for _ in range(2))
    assert a == b and set(COMPONENTS) | {"COMB", "EQUAL", "SV"} <= set(a)
    assert a["COMB"][1] <= min(a[k][1] for k in COMPONENTS) + 1e-12      # smallest standard error
    assert abs(a["COMB"][0] - y.var(ddof=1)) < 6 * a["SV"][1]


def test_adjusted_interval_approaches_normal_interval():
    lo, hi = adjusted_interval(1.0, 0.001, 3.0, 10**6)
    assert np.isclose(lo, 1 - 1.96 * 0.001, atol=1e-5) and np.isclose(hi, 1 + 1.96 * 0.001, atol=1e-5)


@pytest.mark.skipif(not (DATA_DIR / "api.csv").exists(), reason="run scripts/download_data.py first")
def test_reproduces_stored_estimates():
    s = pd.read_csv(ROOT / "results" / "estimates.csv.gz")
    s = s[(s.data == "api") & (s.n == 100) & (s.rep == 0)].set_index("estimator")
    new = estimate_all(*load("api"), 100, 0)
    for k, r in s.iterrows():
        assert np.isclose(new[k][0], r.V, rtol=1e-6), k
