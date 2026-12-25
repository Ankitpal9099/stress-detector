"""API checks. They run against the trained model, so run `python -m src.train` first (skipped otherwise)."""
import pytest
from fastapi.testclient import TestClient

import api
from src import config

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="run `python -m src.train` first")
PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:  # runs the startup that loads the model
        yield c


@pytest.fixture(scope="module")
def meta(client):
    return client.get("/meta").json()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_meta(meta):
    assert len(meta["features"]) == len(config.FEATURE_COLUMNS)
    assert meta["stress_class"] in meta["class_names"]
    assert set(meta["class_medians"]) == set(meta["class_names"])
    assert all(f["min"] <= f["median"] <= f["max"] for f in meta["features"])


def test_predict_returns_probabilities(client, meta):
    r = client.post("/predict", json={"features": meta["class_medians"][meta["stress_class"]]})
    body = r.json()
    assert r.status_code == 200
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-6
    assert body["predicted"] in meta["class_names"]
    if meta["dataset"] == "synthetic":  # a typical High window must be called High
        assert body["predicted"] == "High" and body["stress_probability"] > 0.5


def test_predict_rejects_missing_feature(client, meta):
    features = dict(meta["class_medians"][meta["stress_class"]])
    features.pop("hr_mean")
    r = client.post("/predict", json={"features": features})
    assert r.status_code == 422 and "hr_mean" in r.json()["detail"]


def test_explain_returns_png(client, meta):
    features = meta["class_medians"][meta["stress_class"]]
    r = client.post("/explain", json={"features": features})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:8] == PNG
    assert client.post("/explain", json={"features": features, "class_name": "Nope"}).status_code == 422


def test_replay(client):
    subject = client.get("/subjects").json()[0]
    r = client.get(f"/replay/{subject}").json()
    n = len(r["t"])
    assert n > 0 and len(r["stress_probability"]) == len(r["actual_stress"]) == n
    assert all(0 <= p <= 1 for p in r["stress_probability"])
    assert client.get("/replay/NOPE").status_code == 404


def test_gradcam_matches_deep_availability(client, meta):
    subject = client.get("/subjects").json()[0]
    t = client.get(f"/replay/{subject}").json()["t"][0]
    r = client.get("/gradcam", params={"subject": subject, "t": t})
    if meta["deep"]["available"]:
        assert r.status_code == 200 and r.content[:8] == PNG
    else:
        assert r.status_code == 501


def test_results_and_reports(client):
    assert len(client.get("/results").json()["models"]) >= 4
    assert client.get("/reports/not_a_report.png").status_code == 404
    assert client.get("/reports/..%2Fmeta.json").status_code == 404  # only whitelisted files are served


def test_cors_allows_other_origins(client):
    r = client.get("/health", headers={"Origin": "http://my-frontend.example"})
    assert r.headers["access-control-allow-origin"] in ("*", "http://my-frontend.example")
