from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from fraudpulse.service import create_app

BODY = dict(
    transaction_id="t-A",
    tx_datetime="2026-01-01T10:00:00Z",
    customer_id=5,
    terminal_id=12,
    amount=58.7,
)


@pytest.fixture
def client():
    with TestClient(create_app(":memory:")) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/ready").json()["ready"]
    assert len(client.get("/model-info").json()["features"]) == 24
    assert "fp_model_info" in client.get("/metrics").text


def test_replay(client):
    first = client.post("/v1/score", json=BODY).json()
    assert 0 <= first["risk_score"] <= 1 and first["decision"] in ("review", "pass")
    assert first["history_count"] == 0
    same = client.post("/score", json=BODY | dict(transaction_id="b")).json()
    assert same["history_count"] == 0
    next_tx = BODY | dict(transaction_id="c", tx_datetime="2026-01-01T10:00:01Z")
    assert client.post("/score", json=next_tx).json()["history_count"] == 2
    assert client.post("/score", json=BODY).json() == first
    assert client.post("/score", json=BODY | dict(amount=0)).status_code == 409
    assert (
        client.post("/score", json=BODY | dict(transaction_id="d")).status_code == 409
    )
    assert 'status="409"} 2' in client.get("/metrics").text


def test_duplicate_race(client):
    with ThreadPoolExecutor(4) as pool:
        out = list(
            pool.map(lambda _: client.post("/score", json=BODY).json(), range(8))
        )
    assert all(v == out[0] for v in out)
    assert (
        client.app.state.store.query("select count(*) from events").fetchone()[0] == 1
    )


@pytest.mark.parametrize(
    "patch",
    [
        {"amount": -1},
        {"amount": "NaN"},
        {"amount": True},
        {"customer_id": -3},
        {"terminal_id": "1"},
        {"tx_datetime": "2026-01-01T00:00:00"},
        {"tx_datetime": "2026-01-01T10:00:00.010Z"},
        {"y": 1},
        {"transaction_id": ""},
    ],
)
def test_bad_event(client, patch):
    assert client.post("/score", json=BODY | patch).status_code == 422


def test_size(client):
    assert client.post("/score", content="a" * 5000).status_code == 413


def test_persistence(tmp_path):
    app = create_app(str(tmp_path / "replay.db"))
    with TestClient(app) as c:
        a = c.post("/score", json=BODY).json()
    with TestClient(app) as c:
        assert c.post("/score", json=BODY).json() == a


def test_invalid_amount_cannot_break_the_error_response(client):
    import json

    payload = json.dumps(BODY | dict(amount=float("nan")))
    response = client.post(
        "/v1/score", content=payload, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == "amount"
    assert "NaN" not in response.text


def test_same_instant_different_offset_is_a_retry(client):
    original = client.post("/score", json=BODY).json()
    local = BODY | dict(tx_datetime="2026-01-01T13:00:00+03:00")
    assert client.post("/score", json=local).json() == original


@pytest.mark.parametrize("stamp", ["2026-01-01T10:00Z", "2026-01-01T10:00:00.0000001Z"])
def test_timestamp_precision(client, stamp):
    assert client.post("/score", json=BODY | dict(tx_datetime=stamp)).status_code == 422
