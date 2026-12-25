"""Reconcile both shortlists and stress the seven-day confirmation assumption."""

import duckdb
import numpy as np
import pandas as pd

from .common import ALL, DAY, SPLITS, save
from .holdout import linear_scores, load_holdout
from .metrics import at_k, queue
from .online import Predictor


def compare_queues(payments, baseline, challenger, k=100):
    """Count changes in fraud-positive customer-days, including losses."""

    def selected(scores):
        ranked = queue(payments, scores)
        return ranked.groupby("day").head(k).set_index(["day", "customer"]).y

    picks = pd.concat(
        {"linear": selected(baseline), "trees": selected(challenger)}, axis=1
    )
    hit = picks.eq(1)
    counts = pd.DataFrame(
        {
            "same_reviews": picks.notna().all(axis=1),
            "both_found": hit.linear & hit.trees,
            "linear_only": hit.linear & ~hit.trees,
            "trees_only": hit.trees & ~hit.linear,
        }
    )
    daily = counts.groupby(level="day").sum()
    daily["net"] = daily.trees_only - daily.linear_only
    return daily


def delayed_features(events, delay, lookback=14):
    """Both endpoints are inclusive at one-second resolution."""
    if not 7 <= delay <= 14 or lookback < delay:
        raise ValueError("use a delay of 7 to 14 days")
    with duckdb.connect() as db:
        db.register("payments", events)
        return (
            db.sql(f"""
            SELECT tx, count(*) OVER mature AS known,
                   coalesce(sum(y) OVER mature, 0)::BIGINT AS bad
            FROM payments
            WINDOW mature AS (
                PARTITION BY terminal ORDER BY ts
                RANGE BETWEEN {lookback * DAY} PRECEDING AND {delay * DAY} PRECEDING
            )
        """)
            .df()
            .set_index("tx")
        )


def delay_sweep(test, model):
    first, last = SPLITS["test"]
    events = pd.read_parquet(
        "data/events.parquet",
        columns=["tx", "terminal", "ts", "y"],
        filters=[("day", ">=", first - 21), ("day", "<=", last)],
    )
    features = test[ALL].copy()
    rows = []
    # Fixed horizon simulates a late feed. The second run restores seven
    # days of mature labels using older observations from the same feed.
    for delay in (7, 8, 10, 12, 14):
        for horizon in sorted({14, delay + 7}):
            history = delayed_features(events, delay, horizon).loc[test.tx]
            features[["known", "bad"]] = history.to_numpy()
            features["bad_rate"] = features.bad / (features.known + 2)
            scores = model.score(features)
            if delay == 7:
                np.testing.assert_array_equal(scores, test.score)
            result = at_k(queue(test, scores), 100)
            baseline = at_k(queue(test, linear_scores(features)), 100)
            rows.append(
                {
                    "delay": delay,
                    "lookback": horizon,
                    "with_signal": int((history.bad > 0).sum()),
                    "linear_hits": baseline["hits"],
                    **result,
                }
            )
    return rows


def audit(test, linear, model):
    daily = compare_queues(test, linear, test.score)
    daily.to_csv("reports/queue_overlap.csv")
    # Same resampled dates for both policies. Daily deltas retain within-day pairing.
    draws = np.random.default_rng(42).choice(daily.net, size=(10000, len(daily)))
    summary = daily.sum().to_dict()
    summary.update(
        days_won=int((daily.net > 0).sum()),
        days_tied=int((daily.net == 0).sum()),
        days_lost=int((daily.net < 0).sum()),
        mean_gain=daily.net.mean(),
        mean_gain_ci=np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist(),
    )
    compromised = test[test.scenario == 2]
    summary["terminal_history"] = {
        name: dict(payments=len(group), detected=int(group.flag.sum()))
        for name, group in [
            ("none", compromised[compromised.bad == 0]),
            ("positive", compromised[compromised.bad > 0]),
        ]
    }
    summary["fp_with_history"] = int(((test.y == 0) & test.flag & (test.bad > 0)).sum())
    baseline = queue(test, linear)
    boosted = queue(test, test.score)
    summary["capacity"] = [
        {"k": k, "linear": at_k(baseline, k)["hits"], "trees": at_k(boosted, k)["hits"]}
        for k in (50, 100, 150, 200, 250)
    ]
    summary["delays"] = delay_sweep(test, model)
    summary["version"] = model.meta["model_version"]
    save("reports/queue_audit.json", summary)


if __name__ == "__main__":
    predictor = Predictor()
    test, linear = load_holdout(predictor)
    audit(test, linear, predictor)
