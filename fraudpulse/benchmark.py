"""One ordered HTTP client, including DB commits. Use a fresh replay database."""

import argparse
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from .common import save
from .online import Store


def payload(row):
    return dict(
        transaction_id=str(row.tx),
        customer_id=row.customer,
        terminal_id=row.terminal,
        amount=row.amount,
        tx_datetime=datetime.fromtimestamp(row.ts, timezone.utc).isoformat(),
    )


def bench(client, stream, rate, count):
    lat = []
    errors = 0
    start = time.perf_counter()
    for i in range(count):
        body = payload(next(stream))
        if rate:
            time.sleep(max(0, start + i / rate - time.perf_counter()))
        t = time.perf_counter()
        res = client.post("/v1/score", json=body)
        lat.append(1000 * (time.perf_counter() - t))
        if res.status_code != 200:
            errors += 1
    elapsed = time.perf_counter() - start
    return dict(
        target=rate,
        n=count,
        errors=errors,
        seconds=elapsed,
        rps=count / elapsed,
        p50=np.percentile(lat, 50),
        p95=np.percentile(lat, 95),
        p99=np.percentile(lat, 99),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--seed",
        action="store_true",
        help="initialize the empty DATABASE_URL used by the local service",
    )
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    db = os.getenv("DATABASE_URL", "data/replay.db")
    events = pd.read_parquet(
        "data/events.parquet", filters=[("day", ">=", 149), ("day", "<=", 164)]
    ).sort_values(["ts", "tx"])
    if args.seed:
        store = Store(db)
        store.seed(events[events.day < 163])
        store.close()
    stream = iter(events[events.day >= 163].itertuples(index=False))
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                x.split(":")[-1].strip()
                for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")
            ),
            cpu,
        )
    with httpx.Client(base_url=args.url, trust_env=False) as c:
        meta = c.get("/model-info").raise_for_status().json()
        report = dict(
            model=meta["model_version"],
            cpu=cpu,
            cores=os.cpu_count(),
            os=platform.system(),
            python=platform.python_version(),
            seeded=args.seed,
            db="PostgreSQL" if db.startswith("postgres") else "SQLite",
            runs=[],
        )
        if bench(c, stream, 0, 100)["errors"]:
            raise RuntimeError("warmup failed; use a clean database")
        for rate, n in [(0, 500)] if args.quick else [(20, 6000), (50, 5000)]:
            row = bench(c, stream, rate, n)
            print(row, flush=True)
            report["runs"].append(row)
            save("reports/quick.json" if args.quick else "reports/load.json", report)
        print(c.get("/metrics").text)


if __name__ == "__main__":
    main()
