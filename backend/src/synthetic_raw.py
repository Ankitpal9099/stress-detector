"""Render synthetic raw signal windows (BVP, EDA, TEMP, ACC) for the deep learning stage.

Each window is drawn from a row of the synthetic feature table, so the raw
signals tell the same story (faster pulse, lower HRV, more skin-conductance
responses under stress) that the classic models see as numbers. The match is
loose, not exact. Scores on this data say nothing about real people; for real
results use  python -m src.wesad_loader --wesad-dir <path> --raw

Run:  python -m src.synthetic_raw
"""
import json

import numpy as np
import pandas as pd

from .config import DATASET_INFO, FEATURES_CSV, RAW_FS, WINDOW_S, save_raw

N = RAW_FS * WINDOW_S
T = np.arange(N) / RAW_FS


def _scr_kernel():
    """Shape of one skin-conductance response: quick rise, slow decay, peak = 1."""
    tau = np.arange(0, 30, 1 / RAW_FS)
    k = np.exp(-tau / 4.0) - np.exp(-tau / 0.8)
    return k / k.max()


KERNEL = _scr_kernel()


def render_window(row, rng):
    """One (6, N) float32 window: bvp, eda, temp, acc_x, acc_y, acc_z (acc in g, eda in uS, temp in C)."""
    # Pulse (BVP): one bump per heartbeat, beat-to-beat jitter set by RMSSD
    mean_ibi = 60.0 / row["hr_mean"]
    sigma = max(row["rmssd"] / 1000 / np.sqrt(2), 0.005)
    beats, tb = [], -rng.uniform(0, mean_ibi)
    while tb < WINDOW_S + 1:
        beats.append(tb)
        tb += float(np.clip(rng.normal(mean_ibi, sigma), 0.35, 1.6))
    d = T[:, None] - np.array(beats)[None, :]
    bvp = np.exp(-0.5 * (d / 0.09) ** 2).sum(1) + 0.3 * np.exp(-0.5 * ((d - 0.25) / 0.07) ** 2).sum(1)
    bvp = (bvp * rng.uniform(0.5, 2.0)
           + 0.2 * np.sin(2 * np.pi * 0.1 * T + rng.uniform(0, 2 * np.pi))  # slow baseline wander
           + 0.08 * rng.normal(size=N))

    # Skin conductance: slow tonic level plus one bump per response
    eda = row["eda_mean"] + row["eda_slope"] * (T / 60 - 0.5)
    for onset in rng.uniform(0, WINDOW_S - 5, size=int(row["eda_peaks"])):
        i = int(onset * RAW_FS)
        seg = KERNEL[: N - i]
        eda[i: i + len(seg)] += rng.uniform(0.15, 0.5) * seg
    eda = eda + 0.01 * rng.normal(size=N)

    # Skin temperature: slow drift plus a little sensor noise
    temp = row["temp_mean"] + row["temp_slope"] * (T / 60 - 0.5) + 0.005 * rng.normal(size=N)

    # Accelerometer: gravity on z plus movement noise (mean |diff| of white noise = 1.128 * sigma)
    acc = rng.normal(0, row["movement"] / 1.128, size=(3, N))
    acc[2] += 1.0

    return np.vstack([bvp, eda, temp, acc]).astype(np.float32)


def render_windows(df, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([render_window(r, rng) for r in df.to_dict("records")])


def build(seed=0):
    if DATASET_INFO.exists() and json.loads(DATASET_INFO.read_text())["name"] != "synthetic":
        raise SystemExit("data/features.csv is not the synthetic dataset, so synthetic raw signals would not "
                         "match it. For real data use: python -m src.wesad_loader --wesad-dir <path> --raw")
    if not FEATURES_CSV.exists():
        from .synthetic_data import build as build_features
        build_features()
    df = pd.read_csv(FEATURES_CSV)
    X = render_windows(df, seed)
    save_raw(X, df["label"], df["subject"], df["t"], dataset="synthetic")
    print(f"Wrote {X.shape[0]} synthetic raw windows {X.shape[1:]} to data/raw_windows.npz")


if __name__ == "__main__":
    build()
