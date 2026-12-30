"""Run the simulation. Finished blocks are skipped, so an interrupted run can be continued.

Examples
  python scripts/run_simulation.py --data bike --n 500 --reps 0 50
  python scripts/run_simulation.py --all --jobs 8            # everything behind Tables 6-9
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import MAIN, POPULATIONS, load
from src.estimators import estimate_all

warnings.filterwarnings("ignore")
BLOCK = 50


def reps_in_paper(data, n):
    if data in ("food", "kc2"):
        return 300
    return 1000 if data in MAIN and n == 2000 else 500


def run_block(job):
    data, n, a, b, models, outdir = job
    path = Path(outdir) / f"{data}_{n}_{a:04d}_{b:04d}_{'-'.join(models)}.csv"
    if path.exists():
        return f"skip {path.name}"
    X, y, x_col = load(data)
    rows = [(data, n, r, k, *v) for r in range(a, b) for k, v in estimate_all(X, y, x_col, n, r, models).items()]
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows, columns=["data", "n", "rep", "estimator", "V", "se", "kappa"]).to_csv(tmp, index=False)
    tmp.rename(path)
    return f"done {path.name}"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", choices=list(POPULATIONS))
    p.add_argument("--n", type=int)
    p.add_argument("--reps", type=int, nargs=2, metavar=("START", "END"))
    p.add_argument("--models", default="LR,GB", help="comma-separated: LR, RF, GB, NN")
    p.add_argument("--all", action="store_true", help="all populations, sample sizes and repetitions of Tables 6-9")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", default="results/runs")
    a = p.parse_args()
    if not a.all and (a.data is None or a.n is None or a.reps is None):
        p.error("give --data, --n and --reps, or --all")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    models = tuple(a.models.split(","))
    settings = [(d, n, 0, reps_in_paper(d, n)) for d in POPULATIONS for n in (100, 500, 2000)] if a.all \
        else [(a.data, a.n, *a.reps)]
    jobs = [(d, n, i, min(i + BLOCK, e), models, a.out) for d, n, s, e in settings for i in range(s, e, BLOCK)]
    with Pool(a.jobs) as pool:
        for k, msg in enumerate(pool.imap_unordered(run_block, jobs), 1):
            print(f"[{k}/{len(jobs)}] {msg}", flush=True)
