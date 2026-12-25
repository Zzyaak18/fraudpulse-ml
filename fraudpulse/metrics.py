from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)


def classification(y, flag):
    tn, fp, fn, tp = map(int, confusion_matrix(y, flag, labels=[0, 1]).ravel())
    return dict(
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        precision=tp / max(tp + fp, 1),
        recall=tp / max(tp + fn, 1),
        f1=2 * tp / max(2 * tp + fn + fp, 1),
        fpr=fp / max(tn + fp, 1),
        reviews=tp + fp,
    )


def queue(frame, p, customer=True):
    q = frame[["day", "customer", "tx", "y", "amount"]].assign(score=p)
    if customer:
        q = q.groupby(["day", "customer"], as_index=False).agg(
            score=("score", "max"), y=("y", "max")
        )
    return q.sort_values(
        ["day", "score", "customer" if customer else "tx"],
        ascending=[True, False, True],
    )


def at_k(q, k):
    picked = q.groupby("day").head(k)
    return dict(
        precision=float(picked.y.mean()),
        recall=float(picked.y.sum() / max(1, q.y.sum())),
        hits=int(picked.y.sum()),
        slots=len(picked),
    )


def ranking(frame, p):
    return dict(
        ap=average_precision_score(frame.y, p),
        auc=roc_auc_score(frame.y, p),
        card100=at_k(queue(frame, p), 100),
        tx100=at_k(queue(frame, p, False), 100),
    )


def calibration(y, p):
    return dict(logloss=log_loss(y, p), brier=brier_score_loss(y, p))
