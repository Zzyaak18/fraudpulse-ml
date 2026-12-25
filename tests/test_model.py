import shutil

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from fraudpulse.common import ALL, read
from fraudpulse.evaluate import economic, psi
from fraudpulse.metrics import at_k, queue
from fraudpulse.online import Predictor
from fraudpulse.train import boost, fit


def test_training_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.random((256, len(ALL))), columns=ALL)
    df["y"] = (df.amount > 0.8).astype(int)
    model = boost(iterations=5)
    pred = fit(model, df.iloc[:200], df.iloc[200:], ALL)
    model.save_model(str(tmp_path / "tiny.cbm"))
    other = boost().load_model(str(tmp_path / "tiny.cbm"))
    np.testing.assert_allclose(pred, other.predict_proba(df.iloc[200:][ALL])[:, 1])


def test_model_integrity(tmp_path):
    shutil.copy("artifacts/model.json", tmp_path)
    (tmp_path / "model.cbm").write_bytes(b"wrong")
    with pytest.raises(ValueError):
        Predictor(tmp_path)


def test_explanations():
    model = Predictor()
    for c in read("reports/cases.json"):
        raw = c["base"] + sum(c["shap"].values())
        assert expit(model.meta["slope"] * raw + model.meta["offset"]) == pytest.approx(
            c["score"]
        )
        assert model.score([c["features"][k] for k in ALL]) == pytest.approx(c["score"])


def test_capacity_is_per_customer_day():
    df = pd.DataFrame(
        dict(
            day=[1, 1, 1, 2],
            customer=[1, 1, 2, 1],
            tx=range(4),
            y=[1, 0, 1, 0],
            amount=[10] * 4,
        )
    )
    q = queue(df, [0.1, 0.9, 0.8, 0.2])
    assert at_k(q, 1) == dict(hits=1, slots=2, precision=0.5, recall=0.5)


def test_business_math():
    y = np.array([1, 0, 1])
    out = economic(y, np.array([100, 7, 50]), np.array([1, 1, 0], bool))
    assert out["net"] == 51 and out["loss"] == 99


def test_shift():
    ref = np.arange(100)
    assert psi(ref, ref) == 0 and psi(ref, 2 * ref) > 0.2


def test_gate_and_rollback(tmp_path):
    from fraudpulse.common import digest, save
    from fraudpulse.registry import promote, resolve, rollback

    root = tmp_path / "registry"
    # A deliberately weak fixture precedes the measured release.
    stub = tmp_path / "fixture"
    stub.mkdir()
    x = pd.DataFrame(np.random.default_rng(42).normal(size=(50, len(ALL))), columns=ALL)
    weak = boost(iterations=2).fit(x, (x.amount > 0).astype(int))
    weak.save_model(str(stub / "model.cbm"))
    sha = digest(stub / "model.cbm")
    save(
        stub / "model.json",
        read("artifacts/model.json")
        | dict(sha256=sha, model_version="fp-" + sha[:10], validation_ap=0.01),
    )
    promote(stub, root)
    first = resolve(root)
    promote("artifacts", root)
    assert resolve(root) != first
    with pytest.raises(ValueError):
        promote(stub, root)
    rollback(root)
    assert resolve(root) == first


def test_budget_drops_ties_as_a_group():
    from fraudpulse.train import cutoff

    genuine = np.array([0.85, 0.45, 0.45, 0.1, 0.05])
    threshold = cutoff(genuine, budget=0.4)
    assert sum(genuine >= threshold) == 1
    assert sum(genuine >= cutoff(genuine, budget=0)) == 0
