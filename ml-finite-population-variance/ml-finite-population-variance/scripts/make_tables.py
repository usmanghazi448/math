"""Rebuild Tables 6-9 of the paper as CSV files.

  python scripts/make_tables.py                                  # from the stored estimates
  python scripts/make_tables.py --runs results/runs --out my_tables   # from your own run
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets import MAIN, POPULATIONS
from src.estimators import COMPONENTS, adjusted_interval

Z = 1.96
SIZES = (100, 500, 2000)


def wide(d, col):
    return d.pivot(index="rep", columns="estimator", values=col)


def boot(num, den, idx):
    q = num[idx].mean(1) / den[idx].mean(1)
    return num.mean() / den.mean(), *np.quantile(q, [0.025, 0.975])


def tables_6_7(E, true):
    rng = np.random.default_rng(1)
    t6, t7 = {}, {}
    for d in MAIN:
        g = E[(E.data == d) & (E.n == 2000)]
        V, S, T = wide(g, "V"), wide(g, "se"), true[d]
        err, idx = (V - T) ** 2, rng.integers(0, len(V), (2000, len(V)))
        for k in V:
            r = [100 * v for v in boot(err.SV.to_numpy(), err[k].to_numpy(), idx)]
            t6.setdefault(k, {})[POPULATIONS[d][0]] = "%.0f (%.0f-%.0f)" % tuple(r)
            bias, mcse = 100 * (V[k].mean() / T - 1), 100 * V[k].std() / T / len(V) ** 0.5
            cov = 100 * (abs(V[k] - T) <= Z * S[k]).mean()
            t7.setdefault(k, {})[POPULATIONS[d][0]] = f"{bias:.2f} ({mcse:.2f}) / {cov:.1f}"
    r6 = ["t_1", "t_2", "t_r1", "t_r2", "CAL_LR", "CAL_GB", "PPI_LR", "PPI_GB", "PPIpp_moment_LR", "PPIpp_moment_GB",
          "PPIpp_variance_LR", "PPIpp_variance_GB", "SS_GB"]
    r7 = ["SV", "t_r2", "CAL_GB", "PPIpp_variance_GB", "SS_GB", "CAL_GB_outside"]
    return pd.DataFrame(t6).T.loc[r6], pd.DataFrame(t7).T.loc[r7]


def table_8(E, true):
    rng, rows = np.random.default_rng(1), []
    for d in POPULATIONS:
        for n in SIZES:
            g = E[(E.data == d) & (E.n == n)]
            if g.empty:
                continue
            err = (wide(g, "V") - true[d]) ** 2
            idx = rng.integers(0, len(err), (2000, len(err)))
            best = err[list(COMPONENTS)].mean().idxmin()
            pre = {k: round(100 * err.SV.mean() / err[k].mean()) for k in
                   ("t_r2", "CAL_LR_bounded", "CAL_GB", "SS_GB", "EQUAL", "COMB", "INVERSE_SQ")}
            ratio = "%.2f (%.2f-%.2f)" % boot(err.COMB.to_numpy(), err[best].to_numpy(), idx)
            rows.append({"population": POPULATIONS[d][0], "n": n, "reps": len(err), **pre, "best_component": best,
                         "MSE_COMB_over_best": ratio})
    return pd.DataFrame(rows)


def table_9(E, true):
    rows = []
    for (d, n), g in E[E.estimator == "COMB"].groupby(["data", "n"], sort=False):
        V, se, T = g.V.to_numpy(), g.se.to_numpy(), true[d]
        lo, hi = adjusted_interval(V, se, g.kappa.to_numpy(), n)
        rows.append(dict(population=POPULATIONS[d][0], n=n, coverage_normal=100 * np.mean(abs(V - T) <= Z * se),
                         coverage_adjusted=100 * np.mean((lo <= T) & (T <= hi)),
                         width_ratio=np.median(hi - lo) / np.median(2 * Z * se)))
    full = pd.DataFrame(rows)
    nine = full[full.population != "House sales"].groupby("n")
    hs = full[full.population == "House sales"].set_index("n")
    out = pd.DataFrame({f"nine_{k}": nine[f"coverage_{k}"].agg(lambda v: f"{v.mean():.1f} ({v.min():.1f})")
                        for k in ("normal", "adjusted")})
    out["house_sales_normal"], out["house_sales_adjusted"] = hs.coverage_normal.round(1), hs.coverage_adjusted.round(1)
    out["width_ratio"] = full.groupby("n").width_ratio.mean().round(2)
    return out, full.round(3)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", help="folder written by run_simulation.py; default: results/estimates.csv.gz")
    p.add_argument("--out", default=str(ROOT / "results" / "tables"))
    a = p.parse_args()
    E = pd.concat(map(pd.read_csv, sorted(Path(a.runs).glob("*.csv")))) if a.runs \
        else pd.read_csv(ROOT / "results" / "estimates.csv.gz")
    E = E.drop_duplicates(["data", "n", "rep", "estimator"])
    true = pd.read_csv(ROOT / "results" / "population_variances.csv").set_index("data").S2.to_dict()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    have = set(E[E.n == 2000].data)
    if set(MAIN) <= have:
        for name, t in zip(("table6", "table7"), tables_6_7(E, true)):
            t.to_csv(out / f"{name}.csv"); print(f"\n{name}\n{t.to_string()}")
    t = table_8(E, true); t.to_csv(out / "table8.csv", index=False); print(f"\ntable8\n{t.to_string(index=False)}")
    if len(set(E.data)) == len(POPULATIONS):
        t, full = table_9(E, true)
        t.to_csv(out / "table9.csv"); full.to_csv(out / "table9_by_population.csv", index=False)
        print(f"\ntable9\n{t.to_string()}")
