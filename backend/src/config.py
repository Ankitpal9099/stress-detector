"""Shared paths and feature definitions for the stress detection project."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

FEATURES_CSV = DATA_DIR / "features.csv"
DATASET_INFO = DATA_DIR / "dataset_info.json"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
META_PATH = MODEL_DIR / "meta.json"
HEART_MODEL_PATH = MODEL_DIR / "heart_model.joblib"   # second model that only sees heart signals
HEART_META_PATH = MODEL_DIR / "heart_meta.json"

# Deep learning stage: raw signal windows, shape (windows, channels, samples)
WINDOW_S = 60  # seconds per window, for features and raw windows alike
RAW_FS = 32  # all raw channels are resampled to 32 Hz -> 1920 samples per window
RAW_CHANNELS = ["bvp", "eda", "temp", "acc_x", "acc_y", "acc_z"]
RAW_NPZ = DATA_DIR / "raw_windows.npz"
DEEP_MODEL_PATH = MODEL_DIR / "deep_model.pt"
DEEP_META_PATH = MODEL_DIR / "deep_meta.json"
DEEP_RESULTS = REPORT_DIR / "deep_results.csv"

# column name -> label shown in plots and the dashboard
FEATURES = {
    "hr_mean": "Mean heart rate (bpm)",
    "hr_std": "Heart rate std (bpm)",
    "rmssd": "HRV RMSSD (ms)",
    "sdnn": "HRV SDNN (ms)",
    "eda_mean": "Skin conductance mean (uS)",
    "eda_std": "Skin conductance std (uS)",
    "eda_peaks": "Skin conductance peaks (per window)",
    "eda_slope": "Skin conductance slope (uS/min)",
    "temp_mean": "Skin temperature mean (C)",
    "temp_slope": "Skin temperature slope (C/min)",
    "movement": "Movement intensity (g)",
}
FEATURE_COLUMNS = list(FEATURES)
# what a Bluetooth heart-rate band can measure: heart rate and heart rate variability (needs beat-to-beat intervals)
HEART_FEATURES = ["hr_mean", "hr_std", "rmssd", "sdnn"]


def ensure_dirs():
    for d in (DATA_DIR, MODEL_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def save_dataset(df, name, class_names, stress_class):
    """Write the feature table plus a small JSON describing it (read by train.py and the app)."""
    ensure_dirs()
    df.to_csv(FEATURES_CSV, index=False)
    DATASET_INFO.write_text(
        json.dumps({"name": name, "class_names": class_names, "stress_class": stress_class}, indent=2)
    )


def save_raw(X, y, subject, t, dataset):
    """Write raw signal windows; `dataset` lets train_deep catch a mismatch with features.csv."""
    ensure_dirs()
    # subject as fixed-width strings (not objects) so the file loads with allow_pickle=False
    np.savez(RAW_NPZ, X=np.asarray(X, dtype=np.float32), y=np.asarray(y, dtype=np.int64),
             subject=np.asarray(subject, dtype=str), t=np.asarray(t, dtype=np.int64),
             channels=np.array(RAW_CHANNELS), fs=RAW_FS, dataset=dataset)
