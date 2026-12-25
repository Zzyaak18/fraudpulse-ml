"""One ordered event stream. All writes for a score use the same transaction."""

import json
import math
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import expit

from .common import ALL, DAY, VERSION, digest, read


class Visit(NamedTuple):
    ts: int
    counterparty: int
    amount: float
    outcome: int | None


def vector(
    ts: int,
    amount: float,
    terminal: int,
    by_client: list[Visit],
    by_terminal: list[Visit],
) -> dict[str, float]:
    """The store returns the previous 14 days in chronological order."""
    recent = [row for row in by_client if row.ts >= ts - DAY]
    dest = [row for row in by_terminal if row.ts >= ts - DAY]
    confirmed = [row.outcome for row in by_terminal if row.outcome is not None]
    frauds = sum(confirmed)
    pair = [row for row in by_client if row.counterparty == terminal]
    n1h = sum(row.ts >= ts - 3600 for row in recent)
    n = len(by_client)
    mean = math.fsum(row.amount for row in by_client) / n if n else 0
    variance = math.fsum((row.amount - mean) ** 2 for row in by_client) / n if n else 0
    sd = math.sqrt(variance)
    return dict(
        amount=amount,
        hour=ts // 3600 % 24,
        weekday=(ts // DAY + 3) % 7,
        n1h=n1h,
        n24=len(recent),
        sum24=math.fsum(r.amount for r in recent),
        n14d=n,
        mean14=mean,
        sd14=sd,
        since=ts - by_client[-1].ts if n else -1,
        ratio=amount / (mean + 1),
        z_amount=(amount - mean) / (sd + 1),
        velocity=n1h / (1 + len(recent)),
        visits24=len(dest),
        sales24=math.fsum(r.amount for r in dest),
        visits14=len(by_terminal),
        known=len(confirmed),
        bad=frauds,
        bad_rate=frauds / (len(confirmed) + 2),
        pair14=len(pair),
        new_pair=int(not pair),
        pair_since=ts - pair[-1].ts if pair else -1,
        reach24=len({r.counterparty for r in dest}),
        diversity24=len({r.counterparty for r in recent}),
    )


class Predictor:
    def __init__(self, root="artifacts"):
        root = Path(root)
        self.meta = read(root / "model.json")
        file = root / "model.cbm"
        if (
            digest(file) != self.meta["sha256"]
            or self.meta["feature_version"] != VERSION
        ):
            raise ValueError("incompatible model")
        self.model = CatBoostClassifier().load_model(str(file))
        if self.model.feature_names_ != ALL or self.meta["features"] != ALL:
            raise ValueError("unexpected feature order")

    def score(self, x):
        raw = self.model.predict(x, prediction_type="RawFormulaVal", thread_count=2)
        return expit(self.meta["slope"] * raw + self.meta["offset"])


class Conflict(Exception):
    pass


class Store:
    def __init__(self, url):
        self.pg = url.startswith(("postgresql://", "postgres://"))
        self.lock = threading.RLock()
        if self.pg:
            import psycopg

            self.db = psycopg.connect(url, autocommit=True)
        else:
            self.db = sqlite3.connect(
                url, check_same_thread=False, isolation_level=None
            )
            self.db.execute("PRAGMA journal_mode=WAL")
        for q in Path("sql/schema.sql").read_text().split(";"):
            if q.strip():
                self.db.execute(q)

    def query(self, q, args=()):
        return self.db.execute(q.replace("?", "%s") if self.pg else q, args)

    @contextmanager
    def write(self):
        with self.lock:
            self.db.execute("BEGIN" if self.pg else "BEGIN IMMEDIATE")
            try:
                if self.pg:
                    self.db.execute("SELECT pg_advisory_xact_lock(1741)")
                yield
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def features(self, ts: int, customer: int, terminal: int, amount: float):
        start = ts - 14 * DAY
        client_visits = self.query(
            """SELECT ts, terminal, amount, NULL
               FROM events
               WHERE customer=? AND ts>=? AND ts<?
               ORDER BY ts""",
            (customer, start, ts),
        ).fetchall()
        terminal_visits = self.query(
            """SELECT e.ts, e.customer, e.amount,
                      CASE WHEN e.ts <= ? AND (r.received_at IS NULL OR r.received_at <= ?)
                           THEN e.y END
               FROM events e LEFT JOIN label_receipts r ON r.event_id = e.id
               WHERE e.terminal=? AND e.ts>=? AND e.ts<?
               ORDER BY e.ts""",
            (ts - 7 * DAY, ts, terminal, start, ts),
        ).fetchall()
        return vector(
            ts,
            amount,
            terminal,
            [Visit(*row) for row in client_visits],
            [Visit(*row) for row in terminal_visits],
        )

    def process(self, model, tx, ts, customer, terminal, amount):
        with self.write():
            old = self.query(
                "SELECT ts,customer,terminal,amount,response FROM events WHERE id=?",
                (tx,),
            ).fetchone()
            if old:
                if old[:4] != (ts, customer, terminal, amount) or not old[4]:
                    raise Conflict("transaction_id already used")
                return json.loads(old[4])
            latest = self.query("SELECT max(ts) FROM events").fetchone()[0]
            if latest is not None and ts < latest:
                raise Conflict("late event")
            features = self.features(ts, customer, terminal, amount)
            score = float(model.score(np.asarray([features[name] for name in ALL])))
            out = dict(
                transaction_id=tx,
                risk_score=score,
                decision="review" if score >= model.meta["threshold"] else "pass",
                model_version=model.meta["model_version"],
                feature_version=VERSION,
                history_count=features["n14d"],
            )
            self.query(
                "INSERT INTO events(id,ts,customer,terminal,amount,response) VALUES(?,?,?,?,?,?)",
                (tx, ts, customer, terminal, amount, json.dumps(out)),
            )
            return out

    def seed(self, df):
        with self.write():
            if self.query("SELECT 1 FROM events LIMIT 1").fetchone():
                raise Conflict("use an empty database for replay")
            rows = (
                (str(tx), int(ts), int(c), int(t), float(a), int(y))
                for tx, ts, c, t, a, y in df[
                    ["tx", "ts", "customer", "terminal", "amount", "y"]
                ].itertuples(index=False, name=None)
            )
            if self.pg:
                with self.db.cursor().copy(
                    "COPY events(id,ts,customer,terminal,amount,y) FROM STDIN"
                ) as cp:
                    for row in rows:
                        cp.write_row(row)
            else:
                self.db.executemany(
                    "INSERT INTO events(id,ts,customer,terminal,amount,y) VALUES(?,?,?,?,?,?)",
                    rows,
                )

    def close(self):
        self.db.close()
