import os

import numpy as np
import pandas as pd
import pytest

from fraudpulse.common import ALL, DAY, FOLDS, ORIGIN, SPLITS
from fraudpulse.features import batch
from fraudpulse.ingest import verify
from fraudpulse.online import Store


def toy():
    t = ORIGIN + 20 * DAY
    rows = [
        (-14 * DAY - 1, 1, 1, 2.0, 1),
        (-14 * DAY, 1, 1, 3.0, 1),
        (-7 * DAY, 2, 1, 10.0, 1),
        (-7 * DAY + 1, 1, 1, 4.0, 1),
        (-DAY, 1, 2, 7.0, 0),
        (-3600, 1, 1, 6.0, 0),
        (-1, 1, 1, 5.0, 1),
        (0, 1, 1, 11.0, 1),
        (0, 1, 1, 111.0, 1),
        (1, 1, 1, 20.0, 0),
    ]
    df = pd.DataFrame(rows, columns=["ts", "customer", "terminal", "amount", "y"])
    df["ts"] += t
    df["tx"] = df.index
    df["day"] = (df.ts - ORIGIN) // DAY + 1
    return df


def test_time_fences():
    for part, after in [
        ("train", "validation"),
        ("validation", "calibration"),
        ("calibration", "test"),
    ]:
        assert SPLITS[after][0] - SPLITS[part][1] > 7
    for end, start, stop in FOLDS:
        assert start - end > 7 and start < stop <= 106


def test_boundaries_and_same_second():
    r = batch(toy()).iloc[7]
    assert (r.known, r.bad, r.n14d, r.pair14, r.n1h, r.n24, r.sum24) == (
        2,
        2,
        5,
        4,
        2,
        3,
        18,
    )
    assert (r.since, r.pair_since, r.sales24, r.reach24, r.diversity24) == (
        1,
        1,
        11,
        1,
        2,
    )
    assert r.new_pair == 0 and r.bad_rate == 0.5


def test_future_and_unavailable_labels():
    d = toy()
    expected = batch(d).iloc[7][ALL]
    d.loc[3:, "y"] = 0
    d.loc[8:, "amount"] = 9e6
    np.testing.assert_allclose(batch(d).iloc[7][ALL], expected)
    np.testing.assert_allclose(batch(d.iloc[:8]).iloc[7][ALL], expected)


def test_parity_all_columns():
    df = toy()
    db = Store(":memory:")
    db.seed(df)
    for r in batch(df).itertuples():
        v = db.features(r.ts, r.customer, r.terminal, r.amount)
        assert set(v) == set(ALL)
        np.testing.assert_allclose(
            [v[k] for k in ALL], [getattr(r, k) for k in ALL], atol=1e-6
        )
    db.close()


@pytest.mark.parametrize("bad", ["null", "duplicate", "negative", "order", "label"])
def test_contract(bad):
    df = toy()
    verify(df)
    if bad == "null":
        df.loc[1, "amount"] = np.nan
    if bad == "duplicate":
        df.loc[1, "tx"] = 0
    if bad == "negative":
        df.loc[1, "amount"] = -1
    if bad == "order":
        df = df.iloc[::-1]
    if bad == "label":
        df.loc[1, "y"] = 2
    with pytest.raises(ValueError):
        verify(df)


@pytest.mark.skipif(
    not os.getenv("TEST_PG"), reason="needs an empty PostgreSQL database"
)
def test_postgres_parity():
    db = Store(os.environ["TEST_PG"])
    df = toy()
    db.seed(df)
    r = batch(df).iloc[7]
    v = db.features(int(r.ts), 1, 1, 11.0)
    np.testing.assert_allclose([v[k] for k in ALL], r[ALL], atol=1e-6)
    db.close()


def test_label_ingestion():
    from fraudpulse.labels import attach

    db = Store(":memory:")
    db.query(
        "INSERT INTO events(id,ts,customer,terminal,amount) VALUES(?,?,?,?,?)",
        ("t", ORIGIN, 1, 1, 12),
    )
    records = [dict(transaction_id="t", label=1)]
    with pytest.raises(ValueError):
        attach(db, records, ORIGIN + 7 * DAY - 1)
    attach(db, records, ORIGIN + 7 * DAY)
    assert db.features(ORIGIN + 7 * DAY - 1, 2, 1, 7.0)["bad"] == 0
    assert db.features(ORIGIN + 7 * DAY, 2, 1, 7.0)["bad"] == 1
    db.close()


def test_late_label_is_not_backdated():
    from fraudpulse.labels import attach

    db = Store(":memory:")
    db.query(
        "INSERT INTO events(id,ts,customer,terminal,amount) VALUES(?,?,?,?,?)",
        ("late", ORIGIN, 1, 2, 25.0),
    )
    label = [{"transaction_id": "late", "label": 1}]
    received = ORIGIN + 10 * DAY
    attach(db, label, received)
    attach(db, label, received + DAY)
    assert db.features(received - 1, 4, 2, 12.0)["known"] == 0
    assert db.features(received, 4, 2, 12.0)["bad"] == 1
    assert db.features(ORIGIN + 14 * DAY + 1, 4, 2, 12.0)["bad"] == 0
    db.close()


def test_bad_row_rolls_back_the_whole_label_batch():
    from fraudpulse.labels import attach

    db = Store(":memory:")
    db.query(
        "INSERT INTO events(id,ts,customer,terminal,amount) VALUES(?,?,?,?,?)",
        ("ok", ORIGIN, 1, 2, 25.0),
    )
    labels = [{"transaction_id": key, "label": 1} for key in ["ok", "missing"]]
    with pytest.raises(ValueError):
        attach(db, labels, ORIGIN + 7 * DAY)
    assert db.query("SELECT y FROM events").fetchone() == (None,)
    assert db.query("SELECT count(*) FROM label_receipts").fetchone() == (0,)
    db.close()
