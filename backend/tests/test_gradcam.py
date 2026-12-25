"""Grad-CAM checks (skipped automatically if PyTorch is not installed)."""
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
torch = pytest.importorskip("torch")
from src import deep_model as dm  # noqa: E402
from src import gradcam  # noqa: E402

N = 32 * 60
BURST = slice(1280, 1600)  # seconds 40 to 50


def planted(n, seed):
    """Noise everywhere; class 1 also has a strong oscillation on channel 1 during seconds 40-50 only."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.3, size=(n, 6, N)).astype(np.float32)
    y = np.arange(n) % 2
    burst = 2.0 * np.sin(2 * np.pi * 1.5 * np.arange(BURST.stop - BURST.start) / 32)
    X[y == 1, 1, BURST] += burst
    return X, y


def test_cam_points_at_the_planted_burst():
    """If the class is decided by seconds 40-50 only, Grad-CAM must light up those seconds."""
    Xtr, ytr = planted(160, seed=0)
    model, mean, std = dm.train_model(dm.preprocess(Xtr), ytr, 2, arch="cnn", epochs=8, batch_size=32, seed=0)
    Xte, yte = planted(40, seed=1)
    Xn = dm.normalize(dm.preprocess(Xte), mean, std)
    assert (dm.predict_proba(model, Xn).argmax(1) == yte).mean() > 0.9  # precondition: the model learned it

    inside, outside = [], []
    for i in np.where(yte == 1)[0]:
        cam, _, _ = gradcam.grad_cam(model, Xn[i], class_idx=1)
        inside.append(cam[BURST].mean())
        outside.append(np.delete(cam, np.arange(BURST.start, BURST.stop)).mean())
    assert np.mean(inside) > 1.5 * np.mean(outside), (np.mean(inside), np.mean(outside))


@pytest.mark.parametrize("arch", dm.ARCHS)
def test_cam_shape_range_and_plot(arch):
    model = dm.StressNet(6, 3, arch).eval()
    window = np.random.default_rng(0).normal(size=(6, N)).astype(np.float32)
    mean, std = np.zeros(6, np.float32), np.ones(6, np.float32)
    item = gradcam.explain_window(model, mean, std, window, None, ["a", "b", "c"], "demo")
    assert item["cam"].shape == (N,) and item["cam"].min() >= 0 and item["cam"].max() <= 1
    assert np.isclose(item["proba"].sum(), 1, atol=1e-5)
    fig = gradcam.plot_gradcam([item, item])
    assert len(fig.axes) == 10  # (4 signal panels + 1 Grad-CAM curve) x 2 windows
    matplotlib.pyplot.close(fig)
