"""Download the public source files, build data/<name>.csv and check N and the variance against the paper."""
import io
import sys
import tarfile
import tempfile
import urllib.request
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pyreadr
import rdata
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import DATA_DIR, POPULATIONS

warnings.filterwarnings("ignore")
RAW, TAR = "https://raw.githubusercontent.com/", "https://codeload.github.com/cran/{}/tar.gz/refs/heads/master"


def get(url):
    return urllib.request.urlopen(url, timeout=120).read()


def csv(path):
    return pd.read_csv(io.BytesIO(get(RAW + path)))


def cran(package, member):
    """Return the path of one data file from the GitHub mirror of a CRAN package."""
    with tarfile.open(fileobj=io.BytesIO(get(TAR.format(package)))) as t:
        m = next(x for x in t.getmembers() if x.name.lower().endswith(member.lower()))
        path = Path(tempfile.mkdtemp()) / Path(m.name).name
        path.write_bytes(t.extractfile(m).read())
    return path


def rda(package, member):
    return list(pyreadr.read_r(str(cran(package, member))).values())[0]


def power():
    d = rda("SemiSupervised", "data/powerplant.rda")
    return d[["AT", "V", "AP", "RH"]].assign(Y=d.PE)


def bike():
    d = csv("udacity/deep-learning-v2-pytorch/master/project-bikesharing/Bike-Sharing-Dataset/hour.csv")
    return d[["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum",
              "windspeed"]].assign(Y=d.cnt)


def app():
    d = csv("LuisM78/Appliances-energy-prediction-data/master/energydata_complete.csv")
    t = pd.to_datetime(d.date)
    X = d.drop(columns=["date", "Appliances", "rv1", "rv2"]).astype(float)
    return X.assign(hour=t.dt.hour, weekday=t.dt.weekday, Y=d.Appliances)


def api():
    a = rdata.read_rda(cran("survey", "data/api.rda"))["apipop"]
    X = a[["api99", "meals", "ell", "mobility", "acs.k3", "acs.46", "acs.core", "pct.resp", "not.hsg", "hsg", "some.col",
           "col.grad", "grad.sch", "avg.ed", "full", "emer", "enroll"]].astype(float)
    X["yr.rnd"] = (a["yr.rnd"].astype(str) == "Yes").astype(float)
    for s in "EMH":
        X["stype_" + s] = (a.stype.astype(str) == s).astype(float)
    return X.fillna(X.median()).assign(Y=a.api00.astype(float).values)


def house():
    d = csv("ageron/handson-ml/master/datasets/housing/housing.csv")
    y, o = d.pop("median_house_value"), pd.get_dummies(d.pop("ocean_proximity")).astype(float)
    return d.fillna(d.median()).join(o).assign(Y=y)


def cps():
    c = rda("AER", "data/CPSSW8.rda")
    X = c[["education", "age"]].astype(float).assign(female=(c.gender.astype(str) == "female").astype(float))
    return X.join(pd.get_dummies(c.region.astype(str)).astype(float)).assign(Y=c.earnings)


def diam():
    d = csv("mwaskom/seaborn-data/master/diamonds.csv")
    y = d.pop("price")
    levels = dict(cut=["Fair", "Good", "Very Good", "Premium", "Ideal"], color=list("JIHGFED"),
                  clarity=["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"])
    for c, o in levels.items():
        d[c] = d[c].map({k: i for i, k in enumerate(o)})
    return d.astype(float).assign(Y=y)


def nhanes():
    r = rda("NHANES", "data/NHANESraw.rda")
    r = r[(r.Age >= 20) & r.BPSysAve.notna()].drop_duplicates("ID").reset_index(drop=True)
    X = r[["Age", "BMI", "Height", "Weight", "Pulse", "Poverty", "TotChol", "DirectChol"]].astype(float)
    X = X.fillna(X.median()).assign(female=(r.Gender.astype(str) == "female").astype(float))
    for c in ("Race1", "Education", "Diabetes", "PhysActive", "Smoke100"):
        X = X.join(pd.get_dummies(r[c].astype(object).where(r[c].notna(), "NA").astype(str), prefix=c).astype(float))
    return X.assign(Y=r.BPSysAve.astype(float))


def food():
    b = rda("Ecdat", "data/BudgetFood.rda").dropna().reset_index(drop=True)
    X = b[["totexp", "age", "size", "town"]].astype(float)
    return X.assign(female=(b.sex.astype(str) == "woman").astype(float), Y=b.wfood.astype(float) * 100)


def kc2():
    k = csv("Shreyas3108/house-price-prediction/master/kc_house_data.csv")
    k["month"] = k.date.str[:6].rank(method="dense")
    y = k.drop(columns=["id", "date"], inplace=True) or k.pop("price")
    k = k.astype(float)
    return k.fillna(k.median()).assign(Y=y)


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    bad = []
    for name, (label, _, N, S2) in POPULATIONS.items():
        d = globals()[name]()
        ok = len(d) == N and np.isclose(d.Y.var(), S2, rtol=1e-4) and not d.isna().any().any()
        d.to_csv(DATA_DIR / f"{name}.csv", index=False)
        print(f"{label:13s} N={len(d):6d}  variance={d.Y.var():.6g}  {'matches the paper' if ok else 'DOES NOT MATCH THE PAPER'}")
        bad += [] if ok else [name]
    sys.exit(f"Check these files: {bad}" if bad else 0)
