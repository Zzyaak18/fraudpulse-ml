"""Read the same time partition and reference scores for every diagnostic."""

import numpy as np
import pandas as pd
from scipy.special import expit

from .common import ALL, SPLITS, read


def load_split(name):
    start, stop = SPLITS[name]
    return pd.read_parquet(
        "data/features.parquet", filters=[("day", ">=", start), ("day", "<=", stop)]
    )


def linear_scores(d):
    lr = read("reports/linear.json")
    return expit(
        ((d[ALL].values - np.array(lr["mean"])) / lr["scale"])
        @ np.array([lr["coefficients"][k] for k in ALL])
        + lr["intercept"]
    )


def load_holdout(model):
    d = load_split("test")
    linear = linear_scores(d)
    d["score"] = model.score(d[ALL])
    d["flag"] = d.score >= model.meta["threshold"]
    return d, linear
