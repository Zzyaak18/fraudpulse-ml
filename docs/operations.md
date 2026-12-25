# Operations and reproducibility

## First run

Use Python 3.12 and run commands from the repository root. The bundled model is sufficient for the API, notebooks and unit tests. Use `make setup` inside a new virtual environment for the tested Linux lock. The direct dependency list in requirements.txt is available for other platforms. No GPU is required.

| Command | Input and output |
|---|---|
| `make data` | Download the verified daily snapshot, convert to data/events.parquet and write the manifest |
| `make features` | Build data/features.parquet in DuckDB with four threads and a 4 GB engine memory limit |
| `make train` | Fit the eight comparisons, run seed and fold checks, export the selected model and linear weights |
| `make evaluate` | Compute test metrics, SHAP, drift, overlap, delayed-feedback experiments and plots |
| `make parity` | Check two independent implementations on 1,000 payments |
| `make dashboard` | Embed local reports, CSS and JavaScript into web/index.html |

The full sequence is `make all`. The held-out snapshot in Git belongs to the bundled model. Use a disposable checkout when retraining. The binary ID may change between CatBoost fits even with equivalent predictions. Compare scores and parameters. Rerun the benchmark separately for a new model ID. The dashboard hides measurements for a different model.

### Reproduction check

A second fit from the pinned archive in an isolated Python 3.12 environment produced a different CatBoost file ID. Predictions agreed exactly on all 201,450 held-out payments. The validation AP and daily top-100 hit totals also agreed for all eight runs. To check a new fit, run the following in the original repository and point the second predictor at the new artifacts folder.

~~~python
import numpy as np
from fraudpulse.common import ALL
from fraudpulse.holdout import load_split
from fraudpulse.online import Predictor

payments = load_split("test")[ALL]
original = Predictor()
repeat = Predictor("../rerun/artifacts")
np.testing.assert_allclose(original.score(payments), repeat.score(payments), atol=1e-10, rtol=0)
assert original.meta["threshold"] == repeat.meta["threshold"]
~~~

## Serving

Use one worker and one ordered replay stream. Each request first checks its ID under a write transaction. The database supplies two indexed 14-day histories. The service builds 24 features, scores locally and commits the event and response together. SQLite uses BEGIN IMMEDIATE. PostgreSQL uses a transaction-scoped advisory lock. This design favors deterministic acceptance over concurrent throughput.

| Route | Contract |
|---|---|
| POST /v1/score or /score | [Example request](payment.json). Offset-aware, whole-second ISO timestamps, nonnegative numeric IDs and a finite amount. Response includes score, decision, release, feature version and history count. |
| GET /health and /ready | Process liveness and model plus database check |
| GET /model-info | Threshold, selected trial, feature list, digest and run ID |
| GET /metrics | Prometheus text with status counts, model version and rolling p95 for 2,000 requests |

The dashboard at / shows saved experiments. Its last tab sends new events to this process. Payment requests cannot supply labels. Unlabeled requests still update counts and spending. Use an internal CSV with columns transaction_id,label and call `python -m fraudpulse.labels file.csv --as-of 1768000000` with the appropriate UTC replay epoch. This batch rejects premature, conflicting or unknown labels. Seeded events have a seven-day delay. For each new CSV batch, the service records the supplied receipt time in label_receipts. Repeats preserve the first receipt. If a day-10 outcome is imported before replaying day 8, the earlier score cannot use that label. Rows in one file share a receipt timestamp. A bad row rolls back the batch. Use a fresh demo database when upgrading from a version that did not record receipt times.

Invalid fields return 422. Requests without a known length, chunked bodies or bodies above 4 KiB return 413. A repeated ID with equivalent normalized data gets its first response even after restart. A conflicting ID or older unseen event returns 409. Same-second payments cannot see each other. Start a new database to replay older history. Local demo clients are trusted. Never submit real personal data. Disable access logs as in the run commands. Before any external exposure add authenticated transport, admission limits at a reverse proxy, retention and deletion policies, and dedicated credentials. Do not expose the demo API as a public banking endpoint.

A first request to a clean store can be sent with the example below. Make this call before using the live dashboard because older timestamps will be rejected.

~~~bash
curl -H "Content-Type: application/json" --data @docs/payment.json http://127.0.0.1:8000/v1/score
~~~

## Repeat the load test

First run make data. Pick an empty database accessible to **both** processes. In two shells set the same DATABASE_URL. For local SQLite, use a fresh path such as data/load-01.db. For PostgreSQL use a fresh database URL. Do not reuse the interactive demo database.

1. In the first shell run `make serve`.
2. In the other run `make benchmark`, or `python -m fraudpulse.benchmark --seed --quick` for a 500-call smoke run.
3. Inspect reports/load.json and /metrics. Rebuild with `make dashboard`. Quick runs write a separate file.

Seeded history covers days 149–162. The client sends 100 warm-up events, then unique events from days 163–164 over persistent local HTTP. The pacer targets a schedule and may catch up after delays. Latencies cover individual HTTP round trips excluding time spent waiting for the next scheduled send. No concurrency or saturation estimate is implied.

| CPU reported by Linux · AMD EPYC 9V74, 9 visible CPUs | Requests | Seconds | Actual RPS | p50 ms | p95 ms | p99 ms | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20 RPS | 6,000 | 299.97 | 20.00 | 11.67 | 50.67 | 115.70 | 0 |
| 50 RPS | 5,000 | 104.00 | 48.08 | 13.07 | 54.09 | 117.17 | 0 |

Python 3.12.16, Linux, PostgreSQL 16.2 on loopback, one Uvicorn process. A separate model fit ran on the same host during this benchmark. Latencies include local CPU contention. A single ordered client cannot measure maximum parallel throughput. No Docker container was used. [Request timings](../reports/load.json)

## Monitor and respond

1. Check malformed requests, conflicts and latency. If 409s rise, check producer ordering and duplicate IDs. If latency rises, inspect the single writer and the number of rows fetched per key. A pooled or partitioned design requires explicit ordering and cross-key consistency.
2. Before labels arrive compare feature distributions, scores and review share to days 142–155. The [stress replay](../reports/drift.json) doubles only incoming amounts and recomputes dependent features, holding history fixed. Score PSI rises from .00033 to 1.07244 and review share from 1.19% to 26.97%. PSI uses reference deciles, deduplicated edges and 0.5 smoothing. A separate bin for zero preserves shifts in sparse terminal rates even when all reference deciles are zero. The .2 alert is a local investigation threshold.
3. Check currency units and upstream transformations before retraining. Wait seven days for each cohort, verify label completeness, then review AP, precision, recall and false-positive load. The dashboard hides incomplete daily cohorts. Mean daily AP differs from pooled holdout AP.
4. Only compare challengers with the same split, feature contract and feedback policy. Check calibration, queue metrics, latency and schema parity by hand. Preserve a new independent test period for subsequent iterations.

## Experiments and rollback

Training logs to local MLflow using the pinned skinny client. To inspect the eight saved comparisons without retraining, run `python -m fraudpulse.tracking --restore` once. It imports the summary and champion evidence into fraudpulse-import under mlruns. After a fresh training and evaluation, run `python -m fraudpulse.tracking` to attach evidence to the newly created champion run. For an optional browser UI install mlflow==3.8.1 separately and point `mlflow ui --backend-store-uri ./mlruns` at that directory. The pinned filesystem backend is a local demonstration. Use a managed tracking backend if multiple operators write experiments.

The release registry is local and separate from MLflow tracking. A single operator runs `python -m fraudpulse.registry promote` to initialize data/registry. Start the server with MODEL_DIR=data/registry. For a replacement, provide `--source path/to/candidate`. The gate checks schema, digest, valid threshold and a strict gain in recorded validation AP. It trusts operator-supplied metrics. It does not replace independent evaluation. Switch back with `python -m fraudpulse.registry rollback`. Restart after each switch and verify /model-info. Alias swaps are atomic. Tests exercise rejection and rollback with a temporary fixture.

## Verification

Run `make lint test`. For the PostgreSQL test set TEST_PG to an empty disposable database. Without it one integration test is skipped. For full reconciliation set PARITY_DB to a separate empty PostgreSQL database and run make parity after feature materialization. A fresh SQLite in-memory store is the default. GitHub Actions uses a separate PostgreSQL service, a small training smoke test and a Docker HTTP check. No full model fitting runs on pushes.
