"""Log release evidence after evaluation or restore an exported comparison locally."""

import argparse
import os
from pathlib import Path

import mlflow

from .common import SPLITS, read


def publish(restore=False):
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", Path("mlruns").resolve().as_uri())
    )
    mlflow.set_experiment("fraudpulse-import" if restore else "fraudpulse")
    test = read("reports/test.json")
    meta = read("artifacts/model.json")
    if test["model"] != meta["model_version"]:
        raise ValueError("stale test report")
    for row in read("reports/experiments.json"):
        selected = row["run"] == meta["run"]
        if not selected and not restore:
            continue
        opts = {"run_name": row["name"]} if restore else {"run_id": row["run"]}
        with mlflow.start_run(**opts):
            if restore:
                mlflow.log_params(
                    dict(
                        exported_id=row["run"],
                        features=row["features"],
                        boundaries=str(SPLITS),
                        dataset=read("reports/manifest.json")["payload_sha256"],
                        **row["params"],
                    )
                )
                mlflow.log_metrics(
                    dict(
                        ap=row["ap"],
                        auc=row["auc"],
                        precision100=row["card100"]["precision"],
                        recall100=row["card100"]["recall"],
                        seconds=row["seconds"],
                    )
                )
            if selected:
                mlflow.log_metrics(
                    dict(
                        test_ap=test["champion"]["ap"],
                        test_auc=test["champion"]["auc"],
                        test_precision=test["operating"]["precision"],
                        test_recall=test["operating"]["recall"],
                    )
                )
                mlflow.log_artifacts("artifacts", "release")
                mlflow.log_artifacts("reports", "evidence")
                if Path("reports/load.json").exists():
                    load = read("reports/load.json")
                    if load["model"] == test["model"]:
                        mlflow.log_metrics(
                            {f"p95_ms_{r['target']}rps": r["p95"] for r in load["runs"]}
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--restore", action="store_true")
    publish(p.parse_args().restore)
