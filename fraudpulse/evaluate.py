"""Frozen holdout, error cohorts, capacity curves and model diagnostics."""

import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve

from .common import ALL, save
from .holdout import load_holdout, load_split
from .metrics import at_k, calibration, classification, queue, ranking
from .online import Predictor
from .queue_audit import audit


def economic(y, amount, flag, recovery=0.6, review=2, friction=5):
    m = classification(y, flag)
    captured = float(amount[(y == 1) & flag].sum())
    fraud = float(amount[y == 1].sum())
    value = recovery * captured - review * m["reviews"] - friction * m["fp"]
    return dict(
        captured=captured,
        gross=fraud,
        net=value,
        loss=fraud - value,
        recovery=recovery,
        review_cost=review,
        friction=friction,
    )


def bootstrap(frame, reps=300):
    # Reweight whole days to preserve same-day dependence.
    day = frame.day.to_numpy() - frame.day.min()
    rng = np.random.default_rng(42)
    n = day.max() + 1
    dist = []
    for _ in range(reps):
        w = rng.multinomial(n, [1 / n] * n)[day]
        dist.append(average_precision_score(frame.y, frame.score, sample_weight=w))
    return np.percentile(dist, [2.5, 97.5]).tolist()


def psi(a, b):
    # Terminal fraud rates have a point mass at zero. When all deciles
    # are zero a single [0, inf) bin would hide a surge in nonzero rates.
    breaks = np.unique(np.quantile(a, np.arange(0.1, 1, 0.1)))
    if np.min(a) == 0:
        breaks = np.unique(np.r_[np.nextafter(0.0, 1.0), breaks[breaks > 0]])
    edges = np.r_[-np.inf, breaks, np.inf]

    def frac(x):
        hist = np.histogram(x, edges)[0] + 0.5
        return hist / hist.sum()

    p, q = frac(a), frac(b)
    return float(((q - p) * np.log(q / p)).sum())


def monitoring(model, ref, test):
    ref = ref.copy()
    ref["score"] = model.score(ref[ALL])
    shock = test.copy()
    shock["amount"] *= 2.0
    shock["ratio"] = shock.amount / (shock.mean14 + 1)
    shock["z_amount"] = (shock.amount - shock.mean14) / (shock.sd14 + 1)
    shock["score"] = model.score(shock[ALL])
    rows = {}
    for name, d in [("observed", test), ("shock", shock)]:
        shifts = {
            k: psi(ref[k], d[k])
            for k in ["amount", "n14d", "bad_rate", "ratio", "score"]
        }
        rows[name] = dict(
            psi=shifts,
            alert=max(shifts.values()) > 0.2,
            missing=int(d[ALL].isna().sum().sum()),
            review_share=float((d.score >= model.meta["threshold"]).mean()),
        )
    save("reports/drift.json", rows)


def segments(d):
    rows = []
    for name, group in [
        ("day", d.day),
        ("decile", pd.qcut(d.amount, 10, labels=False) + 1),
        ("new_pair", d.new_pair),
        ("cold", d.n14d == 0),
        ("activity", pd.cut(d.n14d, [-1, 5, 20, 40, np.inf])),
        ("scenario", d.scenario),
    ]:
        for key, b in d.groupby(group, observed=True):
            rows.append(
                dict(
                    segment=name,
                    bucket=str(key),
                    n=len(b),
                    positive=int(b.y.sum()),
                    **classification(b.y, b.flag),
                )
            )
    pd.DataFrame(rows).to_csv("reports/segments.csv", index=False)


def explain(model, d):
    rnd = np.random.default_rng(2026)
    sample = d.sample(6000, random_state=42)
    vals = model.model.get_feature_importance(
        Pool(sample[ALL]), type="ShapValues", thread_count=3
    )
    global_shap = dict(zip(ALL, np.abs(vals[:, :-1]).mean(axis=0).tolist()))
    base = average_precision_score(d.y, d.score)
    permutation = {}
    for name in ALL:
        x = d[ALL].copy()
        x[name] = rnd.permutation(x[name])
        permutation[name] = base - average_precision_score(d.y, model.score(x))
    save(
        "reports/importance.json",
        dict(mean_abs_shap=global_shap, permutation_ap_drop=permutation),
    )
    cases = []
    for label, a, b, n in [
        ("FP", 0, True, 12),
        ("FN", 1, False, 12),
        ("TP", 1, True, 3),
        ("TN", 0, False, 3),
    ]:
        bucket = d[(d.y == a) & (d.flag == b)].sort_values("score", ascending=False)
        cut = bucket.iloc[np.linspace(0, len(bucket) - 1, n, dtype=int)]
        local = model.model.get_feature_importance(
            Pool(cut[ALL]), type="ShapValues", thread_count=2
        )
        for (_, r), v in zip(cut.iterrows(), local):
            cases.append(
                dict(
                    kind=label,
                    tx=int(r.tx),
                    day=int(r.day),
                    ts=int(r.ts),
                    score=r.score,
                    scenario=int(r.scenario),
                    base=v[-1],
                    features={k: float(r[k]) for k in ALL},
                    shap={ALL[i]: v[i] for i in np.argsort(-abs(v[:-1]))},
                )
            )
    save("reports/cases.json", cases)


def main():
    model = Predictor()
    threshold = model.meta["threshold"]
    d, linear = load_holdout(model)
    ref = load_split("calibration")
    audit(d, linear, model)
    report = dict(
        model=model.meta["model_version"],
        rows=len(d),
        positive=int(d.y.sum()),
        prevalence=d.y.mean(),
        amount=ranking(d, d.amount.values),
        linear=ranking(d, linear),
        champion=ranking(d, d.score),
        operating=classification(d.y, d.flag),
        threshold=threshold,
        calibration=calibration(d.y, d.score),
        economics=[
            economic(d.y, d.amount, d.flag, r, c, f)
            for r, c, f in [(0.6, 2, 5), (0.2, 5, 10), (0.8, 1, 1)]
        ],
    )
    print(report, flush=True)
    daily = []
    for day, b in d.groupby("day"):
        q = queue(b, b.score)
        top = q.head(250).y.to_numpy().cumsum()
        daily.append(
            dict(
                day=int(day),
                available=int(day) + 7,
                rows=len(b),
                fraud=b.y.sum(),
                clients=q.y.sum(),
                hits=top.tolist(),
                ap=average_precision_score(b.y, b.score),
                **classification(b.y, b.flag),
            )
        )
    save("reports/days.json", daily)
    report["sensitivity"] = [
        dict(threshold=threshold * k, **classification(d.y, d.score >= threshold * k))
        for k in (0.5, 0.75, 1, 1.25, 1.5)
    ]
    q = queue(d, d.score, False)
    report["tx_capacity"] = {k: at_k(q, k) for k in (25, 50, 100, 150, 200, 250)}
    segments(d)
    monitoring(model, ref, d)
    curves = {}
    for name, p in [("CatBoost", d.score), ("Logistic", linear), ("Amount", d.amount)]:
        prec, rec, _ = precision_recall_curve(d.y, p)
        idx = np.unique(np.linspace(0, len(rec) - 1, 700, dtype=int))
        curves[name] = dict(precision=prec[idx].tolist(), recall=rec[idx].tolist())
        if name != "Amount":
            obs, pred = calibration_curve(d.y, p, n_bins=12)
            curves[name].update(obs=obs.tolist(), pred=pred.tolist())
    save("reports/curves.json", curves)
    explain(model, d)
    report["ap_ci95"] = bootstrap(d)
    save("reports/test.json", report)
    print(report["ap_ci95"])


if __name__ == "__main__":
    main()
