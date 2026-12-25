"""FastAPI backend for the stress level detector.

Run (after `python -m src.train`):   uvicorn api:app --reload
Interactive docs:                    http://localhost:8000/docs

  GET  /health                liveness check
  GET  /meta                  classes, features with slider ranges, model info
  POST /predict               features -> class probabilities
  POST /predict_heart         the 4 heart features -> class probabilities (for a Bluetooth heart-rate band)
  POST /explain               features -> PNG SHAP waterfall (why this prediction)
  GET  /subjects              recorded subjects for the replay
  GET  /replay/{subject}      stress probability per window (feature model, plus deep model if present)
  GET  /gradcam               PNG Grad-CAM of one recorded window (needs the deep model)
  GET  /results               cross-validation scores of every model
  GET  /reports/{name}        saved plots (confusion matrices, SHAP summary, Grad-CAM examples)

Set CORS_ORIGINS (comma separated) to your frontend's address when you deploy; the default "*" allows any site.
"""
import io
import json
import math
import os
import threading
from contextlib import asynccontextmanager

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from src import config
from src.explain import build_explainer, class_explanation, explain

STATE = {}
PLOT_LOCK = threading.Lock()  # matplotlib's pyplot keeps global state, so draw one figure at a time
REPORT_FILES = {"confusion_matrix.png", "confusion_matrix_deep.png", "shap_summary.png", "gradcam_examples.png"}


def load_deep(dataset):
    """Optional PyTorch model plus its raw windows. None if PyTorch, the model or the data is missing."""
    if not (config.DEEP_MODEL_PATH.exists() and config.RAW_NPZ.exists()):
        return None
    try:
        from src import deep_model as dm
    except ImportError:  # PyTorch not installed
        return None
    raw = np.load(config.RAW_NPZ, allow_pickle=False)
    if str(raw["dataset"]) != dataset:
        return None
    model, mean, std, info = dm.load_bundle(config.DEEP_MODEL_PATH)
    return {"model": model, "mean": mean, "std": std, "info": info,
            "subjects": raw["subject"], "t": raw["t"], "X": raw["X"]}


def load_heart():
    """The heart-signals-only model, or None if it has not been trained (older `python -m src.train` runs)."""
    if not (config.HEART_MODEL_PATH.exists() and config.HEART_META_PATH.exists()):
        return None
    return {"model": joblib.load(config.HEART_MODEL_PATH), "meta": json.loads(config.HEART_META_PATH.read_text())}


@asynccontextmanager
async def lifespan(app):
    STATE.clear()
    if config.MODEL_PATH.exists():
        model = joblib.load(config.MODEL_PATH)
        meta = json.loads(config.META_PATH.read_text())
        df = pd.read_csv(config.FEATURES_CSV)
        background = df[config.FEATURE_COLUMNS].sample(min(100, len(df)), random_state=0)
        STATE.update(model=model, meta=meta, df=df, explainer=build_explainer(model, background),
                     deep=load_deep(meta["dataset"]), heart=load_heart())
    yield


app = FastAPI(title="Stress Level Detector API", version="1.0", lifespan=lifespan)
CORS_ORIGINS = [o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip()] or ["*"]
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


class Window(BaseModel):
    features: dict[str, float]
    class_name: str | None = None  # which class to explain; default = the predicted one


class HeartWindow(BaseModel):
    features: dict[str, float]  # at least hr_mean, hr_std, rmssd, sdnn (extra keys are ignored)


def ready():
    if not STATE:
        raise HTTPException(503, "No trained model yet. Run: python -m src.train")
    return STATE


def to_frame(features, columns=None):
    columns = columns or config.FEATURE_COLUMNS
    missing = [f for f in columns if f not in features]
    if missing:
        raise HTTPException(422, f"Missing features: {', '.join(missing)}")
    not_finite = [f for f in columns if not math.isfinite(features[f])]  # NaN / Infinity
    if not_finite:
        raise HTTPException(422, f"Features must be finite numbers: {', '.join(not_finite)}")
    return pd.DataFrame([{f: features[f] for f in columns}])


def summarize(proba, meta):
    """Class probabilities -> the answer shape shared by /predict and /predict_heart."""
    names, stress = meta["class_names"], meta["stress_class"]
    pred = int(np.argmax(proba))
    return {"predicted": names[pred], "confidence": float(proba[pred]),
            "stress_probability": float(proba[stress]),
            "probabilities": {n: float(p) for n, p in zip(names, proba)}}


def class_index(names, name):
    if name not in names:
        raise HTTPException(422, f"Unknown class '{name}'. Use one of: {', '.join(names)}")
    return names.index(name)


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return Response(buf.getvalue(), media_type="image/png")


@app.get("/")
def root():
    return {"service": "Stress Level Detector API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": bool(STATE)}


@app.get("/meta")
def get_meta():
    s = ready()
    m, names = s["meta"], s["meta"]["class_names"]
    specs = []
    for f in config.FEATURE_COLUMNS:
        lo, med, hi = m["feature_ranges"][f]
        specs.append({"name": f, "label": config.FEATURES[f], "min": lo, "median": med, "max": hi,
                      "step": max((hi - lo) / 100, 1e-3)})
    deep = {"available": s["deep"] is not None}
    if s["deep"] is not None and config.DEEP_META_PATH.exists():
        deep.update(json.loads(config.DEEP_META_PATH.read_text()))
    heart = {"available": s.get("heart") is not None}
    if heart["available"]:
        hm = s["heart"]["meta"]
        heart.update({k: hm[k] for k in ("model", "features", "cv_accuracy", "cv_macro_f1")})
    return {
        "dataset": m["dataset"], "class_names": names, "stress_class": names[m["stress_class"]],
        "best_model": m["best_model"], "cv_accuracy": m["cv_accuracy"], "cv_macro_f1": m["cv_macro_f1"],
        "n_windows": m["n_windows"], "n_subjects": m["n_subjects"], "features": specs,
        "class_medians": {names[int(k)]: v for k, v in m["class_medians"].items()}, "deep": deep,
        "heart": heart,
    }


@app.post("/predict")
def predict(body: Window):
    s = ready()
    return summarize(s["model"].predict_proba(to_frame(body.features))[0], s["meta"])


@app.post("/predict_heart")
def predict_heart(body: HeartWindow):
    """Same answer as /predict, from heart rate and HRV only (what a Bluetooth heart-rate band measures)."""
    s = ready()
    if s.get("heart") is None:
        raise HTTPException(501, "The heart-only model is not available on this server. Run: python -m src.train")
    x = to_frame(body.features, config.HEART_FEATURES)
    return {**summarize(s["heart"]["model"].predict_proba(x)[0], s["meta"]), "model": "heart"}


@app.post("/explain")
def explain_prediction(body: Window):
    s = ready()
    x = to_frame(body.features)
    names = s["meta"]["class_names"]
    cls = (class_index(names, body.class_name) if body.class_name
           else int(np.argmax(s["model"].predict_proba(x)[0])))
    exp = class_explanation(explain(s["explainer"], x), cls)
    with PLOT_LOCK:
        plt.figure()
        shap.plots.waterfall(exp[0], show=False)
        return png(plt.gcf())


@app.get("/subjects")
def subjects():
    return sorted(ready()["df"]["subject"].unique().tolist())


@app.get("/replay/{subject}")
def replay(subject: str):
    s = ready()
    sub = s["df"][s["df"]["subject"] == subject].sort_values("t")
    if sub.empty:
        raise HTTPException(404, f"Unknown subject '{subject}'")
    stress = s["meta"]["stress_class"]
    p = s["model"].predict_proba(sub[config.FEATURE_COLUMNS])[:, stress]
    out = {"t": sub["t"].tolist(), "stress_probability": [round(float(v), 4) for v in p],
           "actual_stress": (sub["label"] == stress).astype(int).tolist(), "deep_stress_probability": None}
    deep = s["deep"]
    if deep is not None:
        from src import deep_model as dm
        mask = deep["subjects"] == subject
        if mask.any():
            proba = dm.predict_proba(deep["model"], dm.normalize(dm.preprocess(deep["X"][mask]),
                                                                    deep["mean"], deep["std"]))
            curve = pd.Series(proba[:, stress], index=deep["t"][mask]).reindex(sub["t"])
            out["deep_stress_probability"] = [None if np.isnan(v) else round(float(v), 4) for v in curve]
    return out


@app.get("/gradcam")
def gradcam_window(subject: str, t: int, class_name: str | None = None):
    s = ready()
    deep = s["deep"]
    if deep is None:
        raise HTTPException(501, "The deep model is not available on this server.")
    hit = np.where((deep["subjects"] == subject) & (deep["t"] == t))[0]
    if len(hit) == 0:
        raise HTTPException(404, "No raw window for that subject and t.")
    from src import gradcam
    names = s["meta"]["class_names"]
    cls = class_index(names, class_name) if class_name else None
    with PLOT_LOCK:
        item = gradcam.explain_window(deep["model"], deep["mean"], deep["std"], deep["X"][hit[0]],
                                      cls, names, f"{subject} window {t}")
        return png(gradcam.plot_gradcam([item]))


@app.get("/results")
def results():
    rows = []
    for path in (config.REPORT_DIR / "model_comparison.csv", config.DEEP_RESULTS):
        if path.exists():
            rows += pd.read_csv(path).to_dict("records")
    return {"models": rows}


@app.get("/reports/{name}")
def report(name: str):
    if name not in REPORT_FILES or not (config.REPORT_DIR / name).exists():
        raise HTTPException(404, "No such report")
    return FileResponse(config.REPORT_DIR / name)
