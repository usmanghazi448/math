# Machine-learning-assisted estimation of a finite-population variance

Code and results for the manuscript *Machine-Learning-Assisted Estimation of a Finite-Population Variance under Simple Random Sampling: Theory and a Benchmark Study* (M. Azhar, N. Riaz, M. U. Ahmad, W. Azeem, D. A. Dewi, A. Amjad).

**The problem.** A variable is measured on a simple random sample, while cheap features are known for every unit of the population. How well can machine-learning predictions help to estimate the population variance of that variable?

**The combined estimator (COMB)** is a weighted average of four estimators: calibration on gradient boosting, calibration on a linear model, a semi-supervised estimator and classical regression. The weights are estimated from the sample.

## Main result

Mean squared error (MSE) of each method divided by that of the best of the four components, over ten public populations. A value of 1 is as good as knowing the best component in advance.

| | n = 500 and 2000 (20 settings), worst case | n = 100 (10 settings), worst case |
|---|---|---|
| **COMB** | **1.02** | **1.16** |
| Equal weights | 2.17 | 1.61 |

Limits: with 100 units COMB can lose to a single good estimator, and confidence intervals are too short when a few extreme units dominate the variance (coverage 74% to 89% on the house sales data, against a nominal 95%).

## Quick start

Tested with Python 3.13.

```bash
pip install -r requirements.txt
python scripts/make_tables.py       # rebuild Tables 6-9 from the stored estimates (seconds)
```

To run the estimators yourself:

```bash
python scripts/download_data.py                                    # public data, checked against the paper
python scripts/run_simulation.py --data api --n 100 --reps 0 50    # one setting, 50 samples
python scripts/run_simulation.py --all --jobs 8                    # Tables 6-9: roughly 16 CPU-core hours
python scripts/make_tables.py --runs results/runs --out results/my_tables
python scripts/check_theorem2.py                                   # numerical check of Theorem 2
python -m pytest                                                   # tests
```

A run that is interrupted continues where it stopped.

## Use on your own data

```python
import numpy as np
from src.estimators import estimate_all, adjusted_interval

# X: features of all N units, y: study variable, 0: column of the classical auxiliary variable
result = estimate_all(X, y, 0, n=500, rep=0)
V, se, kappa = result["COMB"]
low, high = adjusted_interval(V, se, kappa, n=500)
```

`estimate_all` is written for simulation: it draws the sample itself, so it needs `y` for the whole population. Predictions are truncated at zero, which assumes a non-negative study variable.

## Contents

| Path | Content |
|---|---|
| `src/estimators.py` | all estimators, COMB, standard errors, adjusted interval |
| `src/learners.py` | linear (ridge) regression, random forest, gradient boosting, neural network |
| `src/datasets.py` | the ten populations |
| `scripts/` | download, simulation, tables, check of Theorem 2 |
| `results/estimates.csv.gz` | every estimate and standard error behind Tables 6-9 |
| `results/tables/` | the tables as CSV files |
| `data/README.md` | data sources |

Names in the results: `SV` sample variance; `t_1`, `t_2`, `t_r1`, `t_r2` classical estimators; `CAL_*` calibrated estimators; `PPI_*`, `PPIpp_*` prediction-powered estimators; `SS_GB` semi-supervised estimator; `COMB`, `EQUAL`, `INVERSE_SQ` combinations. `LR` is linear regression and `GB` gradient boosting.

## What is not covered

Tables 2-5, Figures 2-4 and the supplementary tables come from an earlier run with 100 samples per setting. Its original code is not in this repository. The same design can be run here with `--models LR,RF,GB,NN`, but the samples differ, so the numbers will not match exactly.

The pilot samples used to choose the form of COMB and of the interval are repetitions 1000 to 1099 (`--reps 1000 1100`). They are not used in any table.

## Use of generative AI

Claude (Anthropic) was used to write the code in this repository, as described in Section 6 of the manuscript.

## Licence

The code is under the MIT licence. The data sets have their own terms; see `data/README.md`.
