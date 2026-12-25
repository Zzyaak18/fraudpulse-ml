"""Attach adjudications from a trusted local CSV to the replay store."""

import argparse
import csv
import os

from .common import DAY
from .online import Store


def attach(db, records, as_of):
    with db.write():
        for r in records:
            tx, y = r["transaction_id"], int(r["label"])
            found = db.query("SELECT ts,y FROM events WHERE id=?", (tx,)).fetchone()
            if found is None or y not in (0, 1) or found[0] + 7 * DAY > as_of:
                raise ValueError("missing event, invalid or premature label")
            if found[1] is not None:
                if found[1] != y:
                    raise ValueError("contradictory label")
                continue  # Retries must preserve the first receipt time.
            db.query(
                "INSERT INTO label_receipts(event_id,received_at) VALUES(?,?)",
                (tx, as_of),
            )
            db.query("UPDATE events SET y=? WHERE id=?", (y, tx))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument(
        "--as-of", required=True, type=int, help="UTC epoch seconds of the replay clock"
    )
    args = parser.parse_args()
    db = Store(os.getenv("DATABASE_URL", "data/replay.db"))
    with open(args.file, newline="", encoding="utf-8") as src:
        attach(db, csv.DictReader(src), args.as_of)
    db.close()
