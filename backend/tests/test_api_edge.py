"""Edge cases for the API: bad input, no model, CORS settings, odd paths, parallel requests.
Needs a trained model (`python -m src.train`), otherwise skipped."""
import json
import os
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api
from src import config

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="run `python -m src.train` first")
PNG = b"\x89PNG\r\n\x1a\n"
JSON_HEADERS = {"Content-Type": "application/json"}
BACKEND_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:
        yield c


@pytest.fixture(scope="module")
def meta(client):
    return client.get("/meta").json()


@pytest.fixture(scope="module")
def sample(meta):
    return dict(meta["class_medians"][meta["stress_class"]])


def with_value(sample, **changes):
    return {"features": {**sample, **changes}}


# ---------------------------------------------------------------- predict: input handling
def test_low_and_high_windows_are_ordered(client, meta):
    low = client.post("/predict", json={"features": meta["class_medians"]["Low"]}).json()
    high = client.post("/predict", json={"features": meta["class_medians"]["High"]}).json()
    assert low["stress_probability"] < 0.2 < 0.8 < high["stress_probability"]
    if meta["dataset"] == "synthetic":
        assert low["predicted"] == "Low" and high["predicted"] == "High"


def test_stress_probability_matches_the_stress_class(client, meta, sample):
    body = client.post("/predict", json={"features": sample}).json()
    assert body["stress_probability"] == pytest.approx(body["probabilities"][meta["stress_class"]])
    assert body["confidence"] == pytest.approx(max(body["probabilities"].values()))


@pytest.mark.parametrize("raw", [
    "{not json",                                   # broken JSON
    "[]",                                          # wrong shape
    "{}",                                          # no features key
    '{"features": []}',                            # features is not an object
    '{"features": {"hr_mean": "abc"}}',            # not a number
    '{"features": null}',
])
def test_garbage_bodies_are_422_not_500(client, raw):
    assert client.post("/predict", content=raw, headers=JSON_HEADERS).status_code == 422


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", "null", '"1.5x"', "true"])
def test_non_finite_or_non_numeric_values_are_rejected(client, sample, bad):
    fields = ", ".join(f'"{k}": {v}' for k, v in sample.items() if k != "hr_mean")
    raw = f'{{"features": {{{fields}, "hr_mean": {bad}}}}}'
    for path in ("/predict", "/explain"):
        r = client.post(path, content=raw, headers=JSON_HEADERS)
        # `true` is a valid number for pydantic's float (1.0), so only that one may pass; the rest must be 422
        assert r.status_code == (200 if bad == "true" else 422), (path, bad, r.status_code, r.text[:200])


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", "null", '"1.5x"'])
def test_predict_heart_rejects_non_finite_values(client, sample, bad):
    fields = ", ".join(f'"{k}": {v}' for k, v in sample.items() if k in ("hr_std", "rmssd", "sdnn"))
    r = client.post("/predict_heart", content=f'{{"features": {{{fields}, "hr_mean": {bad}}}}}', headers=JSON_HEADERS)
    assert r.status_code == 422, (bad, r.status_code, r.text[:200])


def test_predict_heart_extreme_values_still_give_valid_probabilities(client, sample):
    for v in (-1e6, 0.0, 1e6):
        r = client.post("/predict_heart", json=with_value(sample, hr_mean=v, rmssd=v))
        assert r.status_code == 200
        assert sum(r.json()["probabilities"].values()) == pytest.approx(1.0)


def test_extra_features_are_ignored(client, sample):
    r = client.post("/predict", json=with_value(sample, not_a_feature=1.0))
    assert r.status_code == 200


def test_extreme_values_still_give_valid_probabilities(client, sample):
    for v in (-1e6, 0.0, 1e6):
        r = client.post("/predict", json=with_value(sample, hr_mean=v, eda_mean=v))
        assert r.status_code == 200
        assert sum(r.json()["probabilities"].values()) == pytest.approx(1.0)


def test_explain_every_class(client, meta, sample):
    for name in meta["class_names"]:
        r = client.post("/explain", json={**with_value(sample), "class_name": name})
        assert r.status_code == 200 and r.content[:8] == PNG, name


# ---------------------------------------------------------------- replay and Grad-CAM
def test_replay_every_subject(client, meta):
    for s in client.get("/subjects").json():
        r = client.get(f"/replay/{s}").json()
        n = len(r["t"])
        assert n > 0 and r["t"] == sorted(r["t"])
        assert len(r["stress_probability"]) == len(r["actual_stress"]) == n
        assert set(r["actual_stress"]) <= {0, 1}
        deep = r["deep_stress_probability"]
        if meta["deep"]["available"]:
            assert deep is not None and len(deep) == n
            assert all(v is None or 0 <= v <= 1 for v in deep)
        else:
            assert deep is None


def test_gradcam_error_paths(client, meta):
    subject = client.get("/subjects").json()[0]
    t = client.get(f"/replay/{subject}").json()["t"][0]
    if not meta["deep"]["available"]:
        assert client.get("/gradcam", params={"subject": subject, "t": t}).status_code == 501
        return
    assert client.get("/gradcam", params={"subject": "NOPE", "t": t}).status_code == 404
    assert client.get("/gradcam", params={"subject": subject, "t": -5}).status_code == 404
    assert client.get("/gradcam", params={"subject": subject}).status_code == 422          # t missing
    assert client.get("/gradcam", params={"subject": subject, "t": "x"}).status_code == 422
    assert client.get("/gradcam", params={"subject": subject, "t": t, "class_name": "Nope"}).status_code == 422


def test_gradcam_every_class(client, meta):
    if not meta["deep"]["available"]:
        pytest.skip("no deep model on this server")
    subject = client.get("/subjects").json()[0]
    t = client.get(f"/replay/{subject}").json()["t"][0]
    for name in [None, *meta["class_names"]]:
        params = {"subject": subject, "t": t, **({"class_name": name} if name else {})}
        r = client.get("/gradcam", params=params)
        assert r.status_code == 200 and r.content[:8] == PNG, name


# ---------------------------------------------------------------- paths that must not leak files
@pytest.mark.parametrize("path", [
    "/reports/%2e%2e%2fmeta.json", "/reports/..%5cmeta.json", "/reports/meta.json",
    "/reports/model_comparison.csv",           # exists on disk but is not on the whitelist
    "/replay/..%2f..%2fapi.py", "/replay/%00", "/models/best_model.joblib", "/api.py",
])
def test_no_file_leaks(client, path):
    assert client.get(path).status_code in (404, 405)


# ---------------------------------------------------------------- CORS
def test_cors_preflight_for_json_post(client):
    r = client.options("/predict", headers={
        "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type"})
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] in ("*", "http://localhost:5173")
    assert "POST" in r.headers["access-control-allow-methods"]
    assert "content-type" in r.headers["access-control-allow-headers"].lower()


def run_with_cors_env(value):
    code = textwrap.dedent("""
        import json
        from fastapi.testclient import TestClient
        import api
        def allow(origin):
            return c.get("/health", headers={"Origin": origin}).headers.get("access-control-allow-origin")
        with TestClient(api.app) as c:
            print(json.dumps({o: allow(o) for o in ["https://good.example", "https://other.example", "https://evil.example"]}))
    """)
    env = {**os.environ, "CORS_ORIGINS": value}
    out = subprocess.run([sys.executable, "-c", code], cwd=BACKEND_DIR, env=env, capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr[-800:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_cors_can_be_restricted_to_listed_origins():
    # a space after the comma is how people usually type the list, so it must work too
    got = run_with_cors_env("https://good.example, https://other.example")
    assert got["https://good.example"] == "https://good.example"
    assert got["https://other.example"] == "https://other.example"
    assert got["https://evil.example"] is None


# ---------------------------------------------------------------- no trained model
def test_without_a_model_the_api_says_503(monkeypatch, tmp_path):
    saved = dict(api.STATE)
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "missing.joblib")
    try:
        with TestClient(api.app) as c:
            assert c.get("/health").json() == {"status": "ok", "model_loaded": False}
            for call in (lambda: c.get("/meta"), lambda: c.get("/subjects"), lambda: c.get("/replay/S01"),
                         lambda: c.post("/predict", json={"features": {}}),
                         lambda: c.get("/gradcam", params={"subject": "S01", "t": 0})):
                r = call()
                assert r.status_code == 503 and "src.train" in r.json()["detail"]
    finally:
        api.STATE.clear()
        api.STATE.update(saved)


# ---------------------------------------------------------------- parallel requests
def test_parallel_requests_all_succeed(client, meta, sample):
    subject = client.get("/subjects").json()[0]
    t = client.get(f"/replay/{subject}").json()["t"][0]

    def call(i):
        kind = i % 3
        if kind == 0:
            r = client.post("/predict", json=with_value(sample, hr_mean=60 + i))
            return r.status_code == 200 and r.json()["predicted"] in meta["class_names"]
        if kind == 1:
            r = client.post("/explain", json=with_value(sample, hr_mean=60 + i))
            return r.status_code == 200 and r.content[:8] == PNG
        if not meta["deep"]["available"]:
            return client.get(f"/replay/{subject}").status_code == 200
        r = client.get("/gradcam", params={"subject": subject, "t": t})
        return r.status_code == 200 and r.content[:8] == PNG

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(call, range(24)))
    assert all(results), results
