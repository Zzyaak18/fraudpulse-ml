"""Convert the pinned handbook snapshot. Never unpickle an unchecked source."""

import hashlib
import io
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .common import DAY, ORIGIN, digest, save

REV = "6e67dbd0a3bfe0d7ec33abc4bce5f37cd4ff0d6a"
URL = (
    "https://codeload.github.com/Fraud-Detection-Handbook/simulated-data-raw/zip/" + REV
)
CHECK = "f4421b64aa1270104ad9752689e28096139cea83c761caa596c3f73279231309"


def verify(df):
    if df.isna().any().any() or df.tx.duplicated().any():
        raise ValueError("null or duplicate event")
    if not (
        df.ts.is_monotonic_increasing
        and df.y.isin([0, 1]).all()
        and np.isfinite(df.amount).all()
        and (df[["amount", "customer", "terminal", "tx"]] >= 0).all().all()
    ):
        raise ValueError("invalid domain or ordering")
    if not (df.day == (df.ts - ORIGIN) // DAY + 1).all():
        raise ValueError("date mismatch")


def load(p):
    if not p.exists():
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(p)
    with zipfile.ZipFile(p) as z:
        names = sorted(f for f in z.namelist() if f.endswith(".pkl"))
        if (
            z.comment.decode() != REV
            or len(names) != 183
            or sum(z.getinfo(n).file_size for n in names) > 150_000_000
        ):
            raise ValueError("unexpected archive")
        parts = [z.read(n) for n in names]
        if hashlib.sha256(b"".join(parts)).hexdigest() != CHECK:
            raise ValueError("untrusted pickle archive")
        data = pd.concat(
            [pd.read_pickle(io.BytesIO(b)) for b in parts], ignore_index=True
        )
    columns = {
        "TRANSACTION_ID": "tx",
        "TX_DATETIME": "stamp",
        "CUSTOMER_ID": "customer",
        "TERMINAL_ID": "terminal",
        "TX_AMOUNT": "amount",
        "TX_TIME_SECONDS": "seconds",
        "TX_TIME_DAYS": "day",
        "TX_FRAUD": "y",
        "TX_FRAUD_SCENARIO": "scenario",
    }
    if set(data.columns) != set(columns):
        raise ValueError(f"source fields changed: {set(data.columns) ^ set(columns)}")
    data = data.rename(columns=columns)
    data["ts"] = data.stamp.astype("datetime64[ns]").astype("int64") // 10**9
    data["day"] += 1
    data = data.drop(columns=["stamp", "seconds"]).astype(
        {
            "customer": "int64",
            "terminal": "int64",
            "tx": "int64",
            "amount": "float64",
            "day": "int32",
            "y": "int8",
            "scenario": "int8",
        }
    )
    verify(data)
    return data


def main():
    df = load(Path("data/source.zip"))
    out = "data/events.parquet"
    df.to_parquet(out, index=False)
    info = dict(
        timestamp=datetime.now(timezone.utc),
        url=URL,
        revision=REV,
        payload_sha256=CHECK,
        parquet_sha256=digest(out),
        rows=len(df),
        first=int(df.ts.min()),
        last=int(df.ts.max()),
        customers=df.customer.nunique(),
        terminals=df.terminal.nunique(),
        nulls=df.isna().sum().sum(),
        duplicates=df.tx.duplicated().sum(),
        positives=df.y.sum(),
        fraud_rate=df.y.mean(),
        transactions_per_customer=df.customer.value_counts().describe().to_dict(),
        amount_by_label=df.groupby("y").amount.describe().T.to_dict(),
    )
    print(info)
    save("reports/manifest.json", info)
    df.groupby("day").agg(
        events=("tx", "size"),
        frauds=("y", "sum"),
        rate=("y", "mean"),
        median=("amount", "median"),
    ).to_csv("reports/daily.csv")


if __name__ == "__main__":
    main()
