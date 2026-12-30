"""Estimators of a finite-population variance under simple random sampling without replacement.

Notation follows the paper: z_i = (y_i - ybar)^2 n/(n-1), g = cross-fitted prediction of y,
q = cross-fitted prediction of the squared deviation, f = n/N.
"""
from itertools import combinations
import numpy as np
from scipy import stats
from .learners import LEARNERS

K = 5
COMPONENTS = ("CAL_GB", "SS_GB", "CAL_LR_bounded", "t_r2")   # components of COMB


def ols(z, W):
    """Slopes and residuals of a least-squares regression with intercept."""
    A = np.column_stack([np.ones(len(z)), W])
    b = np.linalg.lstsq(A, z, rcond=None)[0]
    return b[1:], z - A @ b


def simplex_weights(C):
    """Minimise a'Ca over non-negative weights that sum to one (exact, by enumerating supports)."""
    M, best, arg = len(C), np.inf, None
    for r in range(1, M + 1):
        for idx in combinations(range(M), r):
            A = C[np.ix_(idx, idx)]
            try:
                u = np.linalg.solve(A + 1e-12 * np.trace(A) / r * np.eye(r), np.ones(r))
            except np.linalg.LinAlgError:
                continue
            w = u / u.sum()
            if (w < -1e-10).any():
                continue
            v = w @ A @ w
            if v < best:
                best, arg = v, np.zeros(M)
                arg[list(idx)] = w
    return arg


def standard_error(e, f):
    return np.sqrt((1 - f) * np.var(e, ddof=1) / len(e))


def adjusted_interval(V, se, kappa, n, level=0.95):
    """Log-scale t interval with degrees of freedom from the residual kurtosis (Section 7.7)."""
    nu = np.maximum(2 * n / np.maximum(kappa - (n - 3) / (n - 1), 1e-9), 1.0)
    h = stats.t.ppf(0.5 + level / 2, nu) * se / V
    return V * np.exp(-h), V * np.exp(h)


def _slope01(a, b):
    return float(np.clip(np.cov(a, b)[0, 1] / max(np.var(b, ddof=1), 1e-300), 0, 1))


def estimate_all(X, y, x_col, n, rep, models=("LR", "GB")):
    """Draw sample number `rep` of size n and return {estimator: (V, se, kurtosis of residuals)}."""
    N, f, c = len(y), n / len(y), n / (n - 1)
    rng = np.random.default_rng([20260, n, rep])
    s = rng.choice(N, n, replace=False)
    ys = y[s]
    ybar, s2 = ys.mean(), ys.var(ddof=1)
    z = (ys - ybar) ** 2 * c
    out, resid = {}, {}

    def put(name, V, e):
        d = e - e.mean()
        out[name] = (V, standard_error(e, f), np.mean(d**4) / max(np.mean(d**2) ** 2, 1e-300))
        resid[name] = e

    put("SV", s2, z)

    # classical estimators
    x = X[:, x_col]
    xs = x[s]
    S2x, s2x, Xbar, xbar = x.var(ddof=1), xs.var(ddof=1), x.mean(), xs.mean()
    zx = (xs - xbar) ** 2 * c
    if s2x > 0:
        r = s2 / s2x
        put("t_1", s2 * S2x / s2x, z - r * zx)
        put("t_2", s2 * np.exp((S2x - s2x) / (S2x + s2x)), z - 0.5 * r * zx)
        k, e = ols(z, zx[:, None])
        put("t_r1", s2 + k[0] * (S2x - s2x), e)
        k, e = ols(z, np.column_stack([zx, xs]))
        put("t_r2", s2 + k @ [S2x - s2x, Xbar - xbar], e)
    else:                                   # auxiliary variable constant in the sample
        for name in ("t_1", "t_2", "t_r1", "t_r2"):
            put(name, s2, z)

    folds = np.array_split(rng.permutation(n), K)

    def calibrate(name, g, G, S):
        k, e = ols(z, np.column_stack([(g - g.mean()) ** 2 * c, g]))
        put(name, s2 + k @ [np.mean(S) - g.var(ddof=1), np.mean(G) - g.mean()], e)

    for m in models:
        fit, squared = LEARNERS[m], m in ("RF", "GB")
        g, q, gb = np.empty(n), np.empty(n), np.empty(n)
        G, S, Q, Gout, Sout, qt, Gb, Sb = ([] for _ in range(8))
        for fold in folds:
            tr = np.setdiff1d(np.arange(n), fold)
            Xt, yt = X[s[tr]], ys[tr]
            p = np.maximum(fit(Xt, yt, rng)(X), 0)
            g[fold] = p[s[fold]]
            G.append(p.mean()); S.append(p.var(ddof=1)); Q.append((p**2).mean())
            outside = np.ones(N, bool)
            outside[s[tr]] = False
            Gout.append(p[outside].mean()); Sout.append(p[outside].var(ddof=1))
            if m == "LR":                   # predictions bounded by the training range
                b = np.clip(p, yt.min(), yt.max())
                gb[fold] = b[s[fold]]
                Gb.append(b.mean()); Sb.append(b.var(ddof=1))
            if squared:
                h = np.maximum(fit(Xt, (yt - yt.mean()) ** 2, rng)(X), 0)
                q[fold] = h[s[fold]]
                qt.append(h.mean())
        calibrate(f"CAL_{m}", g, G, S)
        calibrate(f"CAL_{m}_outside", g, Gout, Sout)      # diagnostic of condition A4 (Table 7)
        if m == "LR":
            calibrate("CAL_LR_bounded", gb, Gb, Sb)
        G_, Q_ = np.mean(G), np.mean(Q)

        def ppi(l1, l2):
            m1 = l1 * G_ + np.mean(ys - l1 * g)
            m2 = l2 * Q_ + np.mean(ys**2 - l2 * g**2)
            return N / (N - 1) * (m2 - m1**2), ys**2 - l2 * g**2 - 2 * m1 * (ys - l1 * g)
        put(f"PPI_{m}", *ppi(1, 1))
        put(f"PPIpp_moment_{m}", *ppi(_slope01(ys, g), _slope01(ys**2, g**2)))
        h = g**2 - 2 * ybar * g
        lam = _slope01(z, h)
        put(f"PPIpp_variance_{m}", s2 + lam * (Q_ - 2 * ybar * G_ - h.mean()), z - lam * h)
        if squared:
            put(f"SS_{m}", s2 + np.mean(qt) - q.mean(), z - q)

    if all(k in out for k in COMPONENTS):
        V = np.array([out[k][0] for k in COMPONENTS])
        E = np.column_stack([resid[k] - resid[k].mean() for k in COMPONENTS])
        w = simplex_weights(np.cov(E.T))
        put("COMB", w @ V, E @ w)
        put("EQUAL", V.mean(), E.mean(1))
        n_par = np.array([3, 1, 3, 3])                       # estimated parameters per component
        # weights proportional to the inverse squared residual variances
        iv = ((n - n_par) / (E**2).sum(0)) ** 2
        w = iv / iv.sum()
        put("INVERSE_SQ", w @ V, E @ w)
    return out
