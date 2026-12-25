"""Reconcile SQL with a sequential replay against persisted, mature history."""

import os

import numpy as np
import pandas as pd

from .common import ALL, save
from .online import Predictor, Store


def main():
    db = Store(os.getenv("PARITY_DB", ":memory:"))
    pred = Predictor()
    data = pd.read_parquet(
        "data/events.parquet", filters=[("day", ">=", 149), ("day", "<", 163)]
    )
    db.seed(data)
    df = (
        pd.read_parquet("data/features.parquet", filters=[("day", "==", 163)])
        .sort_values(["ts", "tx"])
        .head(1000)
    )
    expected = pred.score(df[ALL])
    worst = np.zeros(len(ALL))
    online = []
    for r in df.itertuples():
        f = db.features(r.ts, r.customer, r.terminal, r.amount)
        worst = np.maximum(worst, abs(np.array([f[k] - getattr(r, k) for k in ALL])))
        online.append(
            db.process(pred, str(r.tx), r.ts, r.customer, r.terminal, r.amount)[
                "risk_score"
            ]
        )
    np.testing.assert_allclose(worst, 0, atol=1e-5)
    np.testing.assert_allclose(online, expected, atol=1e-10)
    report = dict(
        database="PostgreSQL" if db.pg else "SQLite",
        seed_rows=len(data),
        compared=len(df),
        worst=dict(zip(ALL, worst.tolist())),
        max_score_delta=float(np.max(abs(expected - online))),
    )
    db.close()
    print(report)
    save("reports/parity.json", report)


if __name__ == "__main__":
    main()
