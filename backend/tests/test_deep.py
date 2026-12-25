"""Deep learning stage checks (skipped automatically if PyTorch is not installed)."""
import numpy as np
import pytest

from src import synthetic_data, synthetic_raw

torch = pytest.importorskip("torch")
from src import deep_model as dm  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    df = synthetic_data.generate(n_subjects=3, seed=0)
    X = dm.preprocess(synthetic_raw.render_windows(df, seed=0))
    return X, df["label"].to_numpy()


@pytest.mark.parametrize("arch", dm.ARCHS)
def test_forward_shape(arch):
    out = dm.StressNet(6, 3, arch)(torch.randn(4, 6, 1920))
    assert out.shape == (4, 3)


@pytest.mark.parametrize("arch", dm.ARCHS)
def test_train_predict_and_save_roundtrip(tiny, tmp_path, arch):
    X, y = tiny
    model, mean, std = dm.train_model(X[:120], y[:120], 3, arch, epochs=1, batch_size=32, seed=0)
    proba = dm.predict_proba(model, dm.normalize(X[120:150], mean, std))
    assert proba.shape == (30, 3) and np.allclose(proba.sum(axis=1), 1, atol=1e-4)

    path = tmp_path / "m.pt"
    dm.save_bundle(path, model, mean, std, 3, ["a", "b", "c"])
    model2, mean2, std2, info = dm.load_bundle(path)
    assert info["arch"] == arch and info["class_names"] == ["a", "b", "c"]
    again = dm.predict_proba(model2, dm.normalize(X[120:150], mean2, std2))
    assert np.allclose(proba, again, atol=1e-5)
