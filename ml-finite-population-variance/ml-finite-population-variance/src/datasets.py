"""Load the ten populations. Each data/<name>.csv holds the features and the study variable Y."""
from pathlib import Path
import os
import pandas as pd

DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parents[1] / "data"))

# name: (label in the paper, classical auxiliary variable, population size, population variance)
POPULATIONS = {
    "power":  ("Power plant",  "AT",            9568,  291.282),
    "bike":   ("Bike sharing", "temp",          17379, 32901.46),
    "app":    ("Appliances",   "lights",        19735, 10511.35),
    "api":    ("Schools",      "api99",         6194,  16446.557),
    "house":  ("Housing",      "median_income", 20640, 1.3316148163035e10),
    "cps":    ("Earnings",     "education",     61395, 102.56),
    "diam":   ("Diamonds",     "carat",         53940, 1.591562942e7),
    "nhanes": ("Health",       "Age",           10852, 342.27),
    "food":   ("Food",         "totexp",        23971, 274.3906),
    "kc2":    ("House sales",  "sqft_living",   21613, 1.3478237839724686e11),
}
MAIN = ("power", "bike", "app")


def load(name):
    """Return features X, study variable y and the column index of the classical auxiliary variable."""
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python scripts/download_data.py")
    d = pd.read_csv(path)
    y = d.pop("Y")
    return d.to_numpy(float), y.to_numpy(float), list(d.columns).index(POPULATIONS[name][1])
