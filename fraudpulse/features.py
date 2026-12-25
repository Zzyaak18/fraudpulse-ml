from pathlib import Path
from time import perf_counter

import duckdb

from .common import digest, save

SQL = Path("sql/offline_features.sql").read_text()


def batch(df):
    with duckdb.connect() as con:
        con.register("events", df)
        return con.sql(SQL).df()


def main():
    start = perf_counter()
    with duckdb.connect() as con:
        con.execute("SET threads=4; SET memory_limit='4GB'")
        con.execute("CREATE VIEW events AS SELECT * FROM 'data/events.parquet'")
        con.execute(
            f"COPY ({SQL}) TO 'data/features.parquet' (FORMAT parquet, COMPRESSION zstd)"
        )
        check = con.sql(
            "SELECT count(*),count(DISTINCT tx),sum((n14d=0)::int),sum(new_pair) FROM 'data/features.parquet'"
        ).fetchone()
        if (
            check[0] != check[1]
            or check[0] != con.sql("SELECT count(*) FROM events").fetchone()[0]
        ):
            raise ValueError("cardinality changed")
    stats = dict(
        seconds=perf_counter() - start,
        sql_sha256=digest("sql/offline_features.sql"),
        rows=check[0],
        cold=check[2],
        new_pairs=check[3],
    )
    print(stats)
    save("reports/features.json", stats)


if __name__ == "__main__":
    main()
