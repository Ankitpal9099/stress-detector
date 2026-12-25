"""Synthetic demo data so the whole pipeline runs without downloading anything.

The numbers are invented (loosely following how heart rate, HRV and skin
conductance are known to shift under stress). Scores on this data say nothing
about real people. Use WESAD (see wesad_loader.py) for real results.
"""
import argparse

import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS, save_dataset

CLASS_NAMES = ["Low", "Medium", "High"]
STRESS_CLASS = 2

PROFILE = {
    0: dict(hr_mean=68, hr_std=3.0, rmssd=48, sdnn=55, eda_mean=2.0, eda_std=0.15,
            eda_peaks=3, eda_slope=0.00, temp_mean=33.6, temp_slope=0.00, movement=0.05),
    1: dict(hr_mean=76, hr_std=4.0, rmssd=38, sdnn=46, eda_mean=3.0, eda_std=0.25,
            eda_peaks=6, eda_slope=0.02, temp_mean=33.3, temp_slope=-0.01, movement=0.07),
    2: dict(hr_mean=88, hr_std=5.5, rmssd=24, sdnn=33, eda_mean=4.6, eda_std=0.40,
            eda_peaks=11, eda_slope=0.05, temp_mean=32.9, temp_slope=-0.03, movement=0.06),
}
NOISE = dict(hr_mean=6, hr_std=1.2, rmssd=9, sdnn=10, eda_mean=0.8, eda_std=0.08,
             eda_peaks=2.5, eda_slope=0.03, temp_mean=0.35, temp_slope=0.02, movement=0.03)
SIGNED = {"eda_slope", "temp_slope"}  # the only features that may go negative


def generate(n_subjects=20, seed=42):
    """One 'session' per subject: low -> medium -> high -> low, one row per 60 s window."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(1, n_subjects + 1):
        # every person has their own resting level, which is why subject-wise CV matters
        person = {f: rng.normal(0, 0.8 * NOISE[f]) for f in FEATURE_COLUMNS}
        session = [(0, rng.integers(12, 18)), (1, rng.integers(8, 12)),
                   (2, rng.integers(12, 18)), (0, rng.integers(8, 12))]
        t = 0
        for label, n_windows in session:
            for _ in range(int(n_windows)):
                row = {"subject": f"S{s:02d}", "t": t, "label": label}
                for f in FEATURE_COLUMNS:
                    v = PROFILE[label][f] + person[f] + rng.normal(0, NOISE[f])
                    if f not in SIGNED:
                        v = max(v, 0.01)
                    row[f] = round(float(v), 3)
                row["eda_peaks"] = int(round(row["eda_peaks"]))
                rows.append(row)
                t += 1
    return pd.DataFrame(rows)[["subject", "t", "label", *FEATURE_COLUMNS]]


def build(n_subjects=20, seed=42):
    df = generate(n_subjects, seed)
    save_dataset(df, "synthetic", CLASS_NAMES, STRESS_CLASS)
    print(f"Wrote {len(df)} synthetic windows from {n_subjects} subjects to data/features.csv")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subjects", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build(args.subjects, args.seed)
