# Data

The data files are not stored in this repository. `python scripts/download_data.py` downloads the public source files, builds `data/<name>.csv` and checks the population size and variance against the paper.

| File | Name in the paper | Study variable | Downloaded from | Original source |
|---|---|---|---|---|
| `power.csv` | Power plant | electrical output | R package SemiSupervised | UCI, Combined Cycle Power Plant |
| `bike.csv` | Bike sharing | hourly rentals | public GitHub copy | UCI, Bike Sharing |
| `app.csv` | Appliances | energy use | data author's GitHub | UCI, Appliances Energy Prediction |
| `api.csv` | Schools | Academic Performance Index 2000 | R package survey (`apipop`) | California Department of Education |
| `house.csv` | Housing | median house value | public GitHub copy | Pace and Barry (1997) |
| `cps.csv` | Earnings | average hourly earnings | R package AER (`CPSSW8`) | US Current Population Survey |
| `diam.csv` | Diamonds | price | seaborn-data | R package ggplot2 |
| `nhanes.csv` | Health | systolic blood pressure | R package NHANES (`NHANESraw`) | US National Center for Health Statistics |
| `food.csv` | Food | food share of expenditure (%) | R package Ecdat (`BudgetFood`) | Delgado and Mora (1998) |
| `kc2.csv` | House sales | price | public GitHub copy | King County, Washington |

R packages are read from the CRAN mirror on GitHub. Each source has its own terms of use; the licence of this repository covers the code only.
