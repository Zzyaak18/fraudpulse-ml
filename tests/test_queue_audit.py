"""Small counterexamples to shortcuts in queue and drift evaluation."""

import numpy as np
import pandas as pd
import pytest

from fraudpulse.common import DAY, read
from fraudpulse.evaluate import psi
from fraudpulse.queue_audit import compare_queues, delayed_features


def test_separate_new_hits_from_lost_hits():
    # A and B have fraud on day one. The two queues catch different people
    # and identical totals would conceal the swap.
    payments = pd.DataFrame(
        {
            "day": [1, 1, 1, 1, 2, 2],
            "customer": [1, 1, 2, 3, 1, 2],
            "tx": range(6),
            "amount": [1.0] * 6,
            "y": [0, 1, 1, 0, 1, 0],
        }
    )
    daily = compare_queues(
        payments,
        baseline=[0.9, 0.1, 0.8, 0.2, 0.1, 0.9],
        challenger=[0.1, 0.2, 0.9, 0.3, 0.9, 0.1],
        k=1,
    )
    assert daily.loc[1, ["linear_only", "trees_only", "net"]].tolist() == [1, 1, 0]
    assert daily.loc[2, ["linear_only", "trees_only", "net"]].tolist() == [0, 1, 1]


def test_late_feed_shrinks_usable_history():
    events = pd.DataFrame(
        {
            "ts": np.array([0, 3, 6, 7, 10, 17]) * DAY,
            "terminal": [1, 1, 2, 1, 1, 1],
            "tx": range(6),
            "y": [1, 0, 1, 1, 1, 0],
        }
    )
    assert delayed_features(events, 7).loc[5].tolist() == [3, 2]
    assert delayed_features(events, 10).loc[5].tolist() == [2, 1]
    assert delayed_features(events, 10, 17).loc[5].tolist() == [3, 2]
    assert delayed_features(events, 14).loc[5].tolist() == [1, 0]
    with pytest.raises(ValueError):
        delayed_features(events, 10, 9)


def test_drift_detects_rare_positive_terminal_rates():
    reference = np.r_[np.zeros(995), np.ones(5)]
    recent = np.r_[np.zeros(800), np.ones(200)]
    assert psi(reference, reference) == 0
    assert psi(reference, recent) > 0.2


def test_published_queue_numbers_reconcile():
    audit = read("reports/queue_audit.json")
    test = read("reports/test.json")
    assert test["model"] == audit["version"]
    trees, linear = test["champion"]["card100"], test["linear"]["card100"]
    assert audit["both_found"] + audit["trees_only"] == trees["hits"]
    assert audit["both_found"] + audit["linear_only"] == linear["hits"]
    assert audit["net"] == trees["hits"] - linear["hits"]
    assert audit["delays"][0]["hits"] == trees["hits"]
    assert audit["delays"][0]["linear_hits"] == linear["hits"]


def test_capacity_curve_uses_the_same_daily_budget():
    table = read("reports/queue_audit.json")["capacity"]
    days = read("reports/days.json")
    for point in table:
        assert point["trees"] == sum(day["hits"][point["k"] - 1] for day in days)
    reference = next(point for point in table if point["k"] == 100)
    assert reference["linear"] == read("reports/test.json")["linear"]["card100"]["hits"]
