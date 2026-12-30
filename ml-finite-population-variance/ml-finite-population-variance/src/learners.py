"""Learners. Tuning uses only the training data that is passed in. Each function returns predict(Z)."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def _holdout(n, rng):
    p = rng.permutation(n)
    h = max(1, int(round(0.2 * n)))
    return p[h:], p[:h]


def linear(X, y, rng):
    s = StandardScaler().fit(X)
    m = RidgeCV(alphas=[0.01, 0.1, 1, 10, 100]).fit(s.transform(X), y)
    return lambda Z: m.predict(s.transform(Z))


def random_forest(X, y, rng):
    seed, best = int(rng.integers(2**31)), None
    for share in (0.33, 0.66):
        m = RandomForestRegressor(50, min_samples_leaf=3, max_features=share, oob_score=True,
                                  random_state=seed, n_jobs=1).fit(X, y)
        if best is None or m.oob_score_ > best.oob_score_:
            best = m
    return best.predict


def gradient_boosting(X, y, rng):
    a, b = _holdout(len(y), rng)
    grid = [(0.05, 15), (0.10, 31)]

    def make(rate, leaves):
        return HistGradientBoostingRegressor(max_iter=100, learning_rate=rate, max_leaf_nodes=leaves,
                                             early_stopping=False, random_state=0)
    err = [np.mean((make(*g).fit(X[a], y[a]).predict(X[b]) - y[b]) ** 2) for g in grid]
    return make(*grid[int(np.argmin(err))]).fit(X, y).predict


def neural_network(X, y, rng):
    a, b = _holdout(len(y), rng)
    seed, grid = int(rng.integers(2**31)), [0.1, 1, 10]

    def fit(alpha, X, y):
        s = StandardScaler().fit(X)
        mu, sd = y.mean(), y.std() or 1.0
        m = MLPRegressor(hidden_layer_sizes=(32,), solver="lbfgs", alpha=alpha, max_iter=200,
                         random_state=seed).fit(s.transform(X), (y - mu) / sd)
        return lambda Z: m.predict(s.transform(Z)) * sd + mu
    err = [np.mean((fit(g, X[a], y[a])(X[b]) - y[b]) ** 2) for g in grid]
    return fit(grid[int(np.argmin(err))], X, y)


LEARNERS = {"LR": linear, "RF": random_forest, "GB": gradient_boosting, "NN": neural_network}
