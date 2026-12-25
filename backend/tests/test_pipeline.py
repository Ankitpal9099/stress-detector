"""Quick checks that need no downloaded data. Run:  python -m pytest"""
import numpy as np

from src import synthetic_data, wesad_loader


def test_synthetic_data_shape():
    df = synthetic_data.generate(n_subjects=4, seed=1)
    assert {"subject", "t", "label"} <= set(df.columns)
    assert set(df["label"]) == {0, 1, 2}
    assert df["subject"].nunique() == 4
    assert not df.isna().any().any()


def _fake_wrist(seconds, bpm=72):
    rng = np.random.default_rng(0)
    t = np.arange(seconds * 64) / 64
    return {
        "BVP": (np.sin(2 * np.pi * bpm / 60 * t) + 0.1 * rng.normal(size=t.size)).reshape(-1, 1),
        "EDA": (2 + 0.05 * rng.normal(size=seconds * 4)).reshape(-1, 1),
        "TEMP": (33 + 0.01 * rng.normal(size=seconds * 4)).reshape(-1, 1),
        "ACC": 64 + 2 * rng.normal(size=(seconds * 32, 3)),
    }


def test_wesad_features_from_fake_signals():
    """The loader should recover the heart rate we put in and keep only clean label windows."""
    labels = np.r_[np.full(180 * 700, 1), np.full(180 * 700, 2)]  # 3 min baseline, 3 min stress
    rows = wesad_loader.features_from_signals(_fake_wrist(360), labels, "S99")
    assert {r["label"] for r in rows} == {0, 2}
    assert abs(np.mean([r["hr_mean"] for r in rows]) - 72) < 3
    assert all(set(wesad_loader.FEATURE_COLUMNS) <= set(r) for r in rows)


def test_raw_file_loads_without_pickle(tmp_path, monkeypatch):
    """Regression: pandas string columns are object arrays, which np.load refuses unless pickling is on."""
    import pandas as pd
    from src import config
    for name in ("DATA_DIR", "MODEL_DIR", "REPORT_DIR"):
        monkeypatch.setattr(config, name, tmp_path / name)
    monkeypatch.setattr(config, "RAW_NPZ", tmp_path / "raw.npz")
    subject = pd.Series(["S01", "S01", "S02"], dtype=object)
    config.save_raw(np.zeros((3, 6, 10), np.float32), [0, 1, 2], subject, [0, 1, 0], dataset="synthetic")
    raw = np.load(config.RAW_NPZ, allow_pickle=False)
    assert list(raw["subject"]) == ["S01", "S01", "S02"] and str(raw["dataset"]) == "synthetic"


def test_wesad_raw_windows_from_fake_signals():
    labels = np.r_[np.full(180 * 700, 1), np.full(180 * 700, 2)]
    X, meta = wesad_loader.raw_windows_from_signals(_fake_wrist(360), labels, "S99")
    assert len(X) == len(meta) > 0
    assert all(x.shape == (6, 32 * 60) for x in X)
    assert {m[2] for m in meta} == {0, 2}
    assert all(np.isfinite(x).all() for x in X)


def test_synthetic_raw_windows():
    from src import synthetic_raw
    df = synthetic_data.generate(n_subjects=2, seed=3)
    X = synthetic_raw.render_windows(df, seed=0)
    assert X.shape == (len(df), 6, 32 * 60) and np.isfinite(X).all()
    # stressed windows should have a clearly faster pulse than relaxed ones: count BVP peaks
    from scipy.signal import find_peaks

    def peaks(x):
        return len(find_peaks(x, distance=10, prominence=0.5 * x.std())[0])

    low = np.mean([peaks(X[i, 0]) for i in np.where(df["label"] == 0)[0][:15]])
    high = np.mean([peaks(X[i, 0]) for i in np.where(df["label"] == 2)[0][:15]])
    assert high > low + 5
