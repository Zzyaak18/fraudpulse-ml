"""Model selection never reads the holdout into the training frame."""

import os
import subprocess
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import (
    ALL,
    BASE,
    FOLDS,
    PAIR,
    SPLITS,
    TERMINAL,
    VERSION,
    digest,
    read,
    save,
    subset,
)
from .metrics import calibration, classification, ranking


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, tol=1e-7))


def boost(depth=6, seed=42, weight=1, iterations=180):
    return CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=0.09,
        random_seed=seed,
        thread_count=4,
        scale_pos_weight=weight,
        loss_function="Logloss",
        allow_writing_files=False,
        verbose=False,
    )


def coeff(model):
    return dict(zip(ALL, model[-1].coef_[0].tolist()))


def fit(model, train, validation, features):
    options = {}
    if isinstance(model, CatBoostClassifier):
        options = dict(
            eval_set=(validation[features], validation.y), early_stopping_rounds=24
        )
    model.fit(train[features], train.y, **options)
    return model.predict_proba(validation[features])[:, 1]


def temporal(train):
    folds = []
    for end, start, stop in FOLDS:
        past = train[train.day <= end]
        future = train[train.day.between(start, stop)]
        reference = logistic()
        row = {"train_end": end, "validation": [start, stop]}
        for name, model in [("linear", reference), ("boost", boost(iterations=90))]:
            row[name] = ranking(future, fit(model, past, future, ALL))
        row["coefficients"] = coeff(reference)
        folds.append(row)
    save("reports/folds.json", folds)


def cutoff(negative_scores, budget=0.005):
    """Exclude the first score outside the review allowance, including ties."""
    if not 0 <= budget < 1 or len(negative_scores) == 0:
        raise ValueError("need genuine payments and a budget in [0, 1)")
    ordered = np.sort(negative_scores)[::-1]
    first_excluded = ordered[int(len(ordered) * budget)]
    return float(np.nextafter(first_excluded, np.inf))


def calibrate(champ, c):
    margin = champ.predict(c[ALL], prediction_type="RawFormulaVal")
    early = (c.day <= 148).to_numpy()
    lr = LogisticRegression(C=100).fit(margin[early, None], c.y[early])
    slope, offset = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    raw = expit(margin)
    adjusted = expit(slope * margin + offset)
    y = c.y[~early]
    before = calibration(y, raw[~early])
    after = calibration(y, adjusted[~early])
    if slope <= 0 or after["logloss"] >= before["logloss"]:
        slope, offset = 1.0, 0.0
    p = expit(slope * margin + offset)
    threshold = cutoff(p[c.y == 0])
    save(
        "reports/calibration.json",
        dict(
            raw=before,
            platt=after,
            chosen="raw" if slope == 1 and offset == 0 else "platt",
            budget=0.005,
            operating=classification(c.y, p >= threshold),
        ),
    )
    return dict(slope=slope, offset=offset, threshold=threshold)


def configure_tracking():
    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", Path("mlruns").resolve().as_uri())
    )
    mlflow.set_experiment("fraudpulse")
    info = read("reports/manifest.json")
    try:
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        )
        commit = git.stdout.strip() or "archive"
    except FileNotFoundError:
        commit = "archive"
    return dict(
        dataset=info["payload_sha256"],
        split=str(SPLITS),
        sql=digest("sql/offline_features.sql"),
        version=VERSION,
        source=digest(__file__),
        commit=commit,
    )


def experiments():
    return [
        ("amount", None, ["amount"]),
        ("linear", logistic(), ALL),
        ("clock", boost(), BASE),
        ("no_terminal", boost(), [x for x in ALL if x not in TERMINAL]),
        ("no_edges", boost(), [x for x in ALL if x not in PAIR]),
        ("history_6", boost(), ALL),
        ("history_8", boost(depth=8), ALL),
        ("weighted", boost(weight=8), ALL),
    ]


def run_trial(name, model, features, train, validation, common):
    with mlflow.start_run(run_name=name) as run:
        started = time.perf_counter()
        if model is None:
            predictions = validation.amount.to_numpy()
        else:
            predictions = fit(model, train, validation, features)
        elapsed = time.perf_counter() - started
        scores = ranking(validation, predictions)
        params = (
            model.get_params()
            if isinstance(model, CatBoostClassifier)
            else {"model": str(model)}
        )
        row = dict(
            name=name,
            run=run.info.run_id,
            seconds=elapsed,
            features=len(features),
            params=params,
            **scores,
        )
        if isinstance(model, CatBoostClassifier):
            row["trees"] = model.tree_count_
            path = f"data/{name}.cbm"
            model.save_model(path)
            mlflow.log_artifact(path)
            mlflow.log_dict(
                dict(zip(features, model.feature_importances_.tolist())),
                "importance.json",
            )
        elif name == "linear":
            save(
                "reports/linear.json",
                dict(
                    coefficients=coeff(model),
                    intercept=model[-1].intercept_[0],
                    mean=model[0].mean_.tolist(),
                    scale=model[0].scale_.tolist(),
                ),
            )
            mlflow.log_artifact("reports/linear.json")
        mlflow.log_params({**common, **params, "features": ",".join(features)})
        mlflow.log_metrics(
            dict(
                ap=scores["ap"],
                auc=scores["auc"],
                precision100=scores["card100"]["precision"],
                recall100=scores["card100"]["recall"],
                seconds=elapsed,
            )
        )
        print(
            f"{name:<14} AP {scores['ap']:.4f}  hits {scores['card100']['hits']}",
            flush=True,
        )
        return row


def main():
    common = configure_tracking()
    df = pd.read_parquet(
        "data/features.parquet",
        filters=[
            ("day", ">=", SPLITS["train"][0]),
            ("day", "<=", SPLITS["calibration"][1]),
        ],
    )
    train, val, cal = [subset(df, k) for k in ("train", "validation", "calibration")]
    rows, candidates = [], {}
    for name, model, features in experiments():
        rows.append(run_trial(name, model, features, train, val, common))
        # Controls and ablations are diagnostics, outside the selection pool.
        if isinstance(model, CatBoostClassifier) and features == ALL:
            candidates[name] = model
    save("reports/experiments.json", rows)
    best = max((r for r in rows if r["name"] in candidates), key=lambda r: r["ap"])
    champ = candidates[best["name"]]
    path = Path("artifacts/model.cbm")
    champ.save_model(str(path))
    meta = dict(
        model_version="fp-" + digest(path)[:10],
        sha256=digest(path),
        feature_version=VERSION,
        features=ALL,
        selected=best["name"],
        run=best["run"],
        validation_ap=best["ap"],
        **calibrate(champ, cal),
    )
    save("artifacts/model.json", meta)
    print(meta, flush=True)
    with mlflow.start_run(run_id=best["run"]):
        mlflow.log_artifact("artifacts/model.json")
        mlflow.log_artifact("reports/calibration.json")
    seeds = {42: best["ap"]}
    for seed in [11, 73]:
        m = boost(
            depth=best["params"]["depth"],
            seed=seed,
            weight=best["params"]["scale_pos_weight"],
        )
        seeds[seed] = ranking(val, fit(m, train, val, ALL))["ap"]
    save("reports/seeds.json", seeds)
    temporal(train)


if __name__ == "__main__":
    main()
