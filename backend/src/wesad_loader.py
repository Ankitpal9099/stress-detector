"""Turn the WESAD dataset into the files the rest of the project uses.

Get WESAD (about 2 GB) from the dataset authors (search "WESAD Wearable Stress
and Affect Detection", hosted on the UCI repository), unzip it, and point
--wesad-dir at the folder that contains S2/, S3/, ...

We use the wrist-worn Empatica E4 signals (BVP, EDA, TEMP, ACC), so the model
only needs what a smartwatch can measure. WESAD labels: 1=baseline, 2=stress,
3=amusement; everything else (transient, meditation, ignored) is dropped.

  python -m src.wesad_loader --wesad-dir <path>          -> data/features.csv
  python -m src.wesad_loader --wesad-dir <path> --raw    -> also data/raw_windows.npz (deep learning stage)

The .pkl files are Python pickles: only load files from the official source.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from .config import FEATURE_COLUMNS, RAW_FS, WINDOW_S, save_dataset, save_raw

FS_BVP, FS_EDA, FS_TEMP, FS_ACC, FS_LABEL = 64, 4, 4, 32, 700
STEP_S, MIN_PURITY = 30, 0.9
LABEL_MAP = {1: 0, 3: 1, 2: 2}  # WESAD label -> our class index
CLASS_NAMES = ["Baseline", "Amusement", "Stress"]
STRESS_CLASS = 2


def _slope_per_min(x, fs):
    t = np.arange(len(x)) / fs / 60.0
    return float(np.polyfit(t, x, 1)[0])


def _pulse_features(bvp, fs):
    """Heart rate and HRV from a filtered BVP window, or None if the signal is too poor."""
    peaks, _ = find_peaks(bvp, distance=int(0.35 * fs), prominence=0.5 * np.std(bvp))
    ibi = np.diff(peaks) / fs
    ibi = ibi[(ibi > 0.3) & (ibi < 1.5)]  # drop physiologically impossible intervals
    if len(ibi) < 8:
        return None
    diffs = np.diff(ibi) * 1000
    return {
        "hr_mean": float(np.mean(60 / ibi)),
        "hr_std": float(np.std(60 / ibi)),
        "rmssd": float(np.sqrt(np.mean(diffs ** 2))),
        "sdnn": float(np.std(ibi) * 1000),
    }


def _prepare(wrist, labels):
    """Clean arrays for one subject: filtered BVP, EDA, TEMP, ACC in g, labels, usable duration (s)."""
    sos = butter(3, [0.5, 8.0], btype="band", fs=FS_BVP, output="sos")
    sig = {
        "bvp": sosfiltfilt(sos, np.asarray(wrist["BVP"], dtype=float).ravel()),
        "eda": np.asarray(wrist["EDA"], dtype=float).ravel(),
        "temp": np.asarray(wrist["TEMP"], dtype=float).ravel(),
        "acc": np.asarray(wrist["ACC"], dtype=float) / 64.0,  # E4 accelerometer: 64 counts = 1 g
    }
    labels = np.asarray(labels).ravel()
    duration = min(len(sig["bvp"]) / FS_BVP, len(sig["eda"]) / FS_EDA, len(sig["temp"]) / FS_TEMP,
                   len(sig["acc"]) / FS_ACC, len(labels) / FS_LABEL)
    return sig, labels, duration


def _cut(x, fs, t0):
    return x[int(t0 * fs): int((t0 + WINDOW_S) * fs)]


def _valid_windows(labels, duration):
    """Yield (start second, class index) for each 60 s window (30 s step) with clean enough labels."""
    t0 = 0
    while t0 + WINDOW_S <= duration:
        seg = _cut(labels, FS_LABEL, t0)
        values, counts = np.unique(seg, return_counts=True)
        major = int(values[counts.argmax()])
        if major in LABEL_MAP and counts.max() / len(seg) >= MIN_PURITY:
            yield t0, LABEL_MAP[major]
        t0 += STEP_S


def features_from_signals(wrist, labels, subject):
    """Hand-crafted features (HR, HRV, EDA, temp, movement) per window, for the classic models."""
    sig, labels, duration = _prepare(wrist, labels)
    acc_mag = np.linalg.norm(sig["acc"], axis=1)
    rows = []
    for t0, cls in _valid_windows(labels, duration):
        pulse = _pulse_features(_cut(sig["bvp"], FS_BVP, t0), FS_BVP)
        if pulse is None:
            continue
        e, tp, a = _cut(sig["eda"], FS_EDA, t0), _cut(sig["temp"], FS_TEMP, t0), _cut(acc_mag, FS_ACC, t0)
        rows.append({
            "subject": subject, "t": int(t0 // STEP_S), "label": cls,
            **pulse,
            "eda_mean": float(e.mean()), "eda_std": float(e.std()),
            "eda_peaks": len(find_peaks(uniform_filter1d(e, 4), prominence=0.02)[0]),
            "eda_slope": _slope_per_min(e, FS_EDA),
            "temp_mean": float(tp.mean()), "temp_slope": _slope_per_min(tp, FS_TEMP),
            "movement": float(np.mean(np.abs(np.diff(a)))),
        })
    return rows


def raw_windows_from_signals(wrist, labels, subject):
    """Raw windows for the deep learning stage: arrays of shape (6, 32 Hz * 60 s) plus (subject, t, label)."""
    sig, labels, duration = _prepare(wrist, labels)
    n = RAW_FS * WINDOW_S
    grid = np.arange(n) / RAW_FS
    bvp32 = sig["bvp"][:: FS_BVP // RAW_FS]  # already band-limited to 8 Hz, so no aliasing at 16 Hz
    X, meta = [], []
    for t0, cls in _valid_windows(labels, duration):
        b, a = _cut(bvp32, RAW_FS, t0), _cut(sig["acc"], FS_ACC, t0)
        e, tp = _cut(sig["eda"], FS_EDA, t0), _cut(sig["temp"], FS_TEMP, t0)
        if min(len(b), len(a)) < n or min(len(e), len(tp)) < WINDOW_S * FS_EDA:
            continue
        X.append(np.vstack([
            b[:n],
            np.interp(grid, np.arange(len(e)) / FS_EDA, e),    # 4 Hz -> 32 Hz
            np.interp(grid, np.arange(len(tp)) / FS_TEMP, tp),
            a[:n].T,
        ]).astype(np.float32))
        meta.append((subject, int(t0 // STEP_S), cls))
    return X, meta


def build(wesad_dir, save=True, raw=False):
    rows, raw_x, raw_meta = [], [], []
    for folder in sorted(p for p in Path(wesad_dir).glob("S*") if p.is_dir()):
        pkl = folder / f"{folder.name}.pkl"
        if not pkl.exists():
            continue
        with open(pkl, "rb") as f:
            data = pickle.load(f, encoding="latin1")
        wrist, labels = data["signal"]["wrist"], data["label"]
        subject_rows = features_from_signals(wrist, labels, folder.name)
        msg = f"{folder.name}: {len(subject_rows)} windows"
        if raw:
            x, meta = raw_windows_from_signals(wrist, labels, folder.name)
            raw_x += x
            raw_meta += meta
            msg += f", {len(x)} raw"
        print(msg)
        rows += subject_rows
    if not rows:
        raise SystemExit(f"No S*/S*.pkl files with usable windows found in {wesad_dir}")
    df = pd.DataFrame(rows)[["subject", "t", "label", *FEATURE_COLUMNS]]
    if save:
        save_dataset(df, "WESAD", CLASS_NAMES, STRESS_CLASS)
        print(f"Wrote {len(df)} windows to data/features.csv")
        if raw and raw_x:
            subject, t, y = zip(*raw_meta)
            save_raw(np.stack(raw_x), y, subject, t, dataset="WESAD")
            print(f"Wrote {len(raw_x)} raw windows to data/raw_windows.npz")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wesad-dir", required=True, help="folder containing S2/, S3/, ...")
    ap.add_argument("--raw", action="store_true", help="also save raw signal windows for the deep learning stage")
    args = ap.parse_args()
    build(args.wesad_dir, raw=args.raw)
