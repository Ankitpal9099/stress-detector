"""Grad-CAM for the raw-signal model: which seconds of a window pushed it toward a class?

Grad-CAM weights each of the CNN's feature maps by how much the class score grows when that
map grows, adds them up, and keeps the positive part. The result is one importance value per
time step (about 1 s each), stretched back over the 60 s window and drawn as a red band behind
the signals. It tells you WHEN the model looked, not which channel it relied on.

Run:  python -m src.gradcam                       -> reports/gradcam_examples.png (one window per class)
      python -m src.gradcam --subject S03 --t 25  -> reports/gradcam_S03_t25.png
Needs the deep learning stage:  pip install -r requirements-deep.txt  then  python -m src.train_deep
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from . import deep_model as dm
from .config import DATASET_INFO, DEEP_MODEL_PATH, RAW_FS, RAW_NPZ, REPORT_DIR, WINDOW_S, ensure_dirs

PANELS = ["BVP pulse (z-scored)", "Skin conductance (uS)", "Skin temperature (C)", "Movement |acc| (g)"]


def grad_cam(model, x_norm, class_idx=None, device="cpu"):
    """Grad-CAM over time for one window.

    x_norm: (channels, samples), already preprocessed and normalized.
    class_idx: class to explain; None explains the model's own prediction.
    Returns (cam, proba, class_idx): cam has one value in [0, 1] per sample.
    """
    model.eval()
    model.to(device)
    x = torch.from_numpy(np.ascontiguousarray(x_norm[None], dtype=np.float32)).to(device)
    with torch.backends.cudnn.flags(enabled=False), torch.enable_grad():  # cuDNN LSTMs can't backprop in eval mode
        feats = model.encode(x)  # (1, channels, steps)
        logits = model.classify(feats)
        proba = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        c = int(proba.argmax()) if class_idx is None else int(class_idx)
        (grads,) = torch.autograd.grad(logits[0, c], feats)
    weights = grads.mean(dim=2, keepdim=True)  # one weight per feature map
    cam = torch.relu((weights * feats).sum(dim=1))[0].detach().cpu().numpy()  # (steps,)

    n = x_norm.shape[1]
    centers = (np.arange(len(cam)) + 0.5) * n / len(cam)  # stretch the steps back over the window
    cam = np.interp(np.arange(n), centers, cam)
    peak = cam.max()
    return (cam / peak if peak > 1e-12 else np.zeros_like(cam)), proba, c


def explain_window(model, mean, std, window_raw, class_idx, class_names, label="", device="cpu"):
    """Everything plot_gradcam needs for one raw (channels, samples) window."""
    w = dm.preprocess(window_raw[None])[0]
    cam, proba, c = grad_cam(model, dm.normalize(w[None], mean, std)[0], class_idx, device)
    pred = int(proba.argmax())
    head = f"{label}  " if label else ""
    return {"window": w, "cam": cam, "class_idx": c, "proba": proba,
            "title": f"{head}explaining '{class_names[c]}'\nmodel says {class_names[pred]} ({proba[pred]:.0%})"}


# red that is transparent at 0 (no influence) and vivid at 1 (strongest second in the window)
CAM_CMAP = LinearSegmentedColormap.from_list("cam", [(1.0, 0.25, 0.1, 0.0), (1.0, 0.1, 0.05, 0.8)])


def plot_gradcam(items):
    """One column per explained window: four signal panels with the Grad-CAM band behind them,
    and a bottom row plotting the Grad-CAM values themselves (so a flat, whole-window answer is visible)."""
    n = len(items)
    t = np.arange(items[0]["window"].shape[1]) / RAW_FS
    rows = len(PANELS) + 1
    fig, axes = plt.subplots(rows, n, figsize=(max(5.2 * n, 9), 8.5), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": [1] * len(PANELS) + [0.6]})
    for j, item in enumerate(items):
        w, cam = item["window"], item["cam"]
        series = [w[0], w[1], w[2], np.linalg.norm(w[3:6], axis=0)]
        for i, y in enumerate(series):
            ax = axes[i, j]
            lo, hi = float(y.min()), float(y.max())
            pad = 0.06 * (hi - lo) + 1e-9
            ax.imshow(cam[None, :], extent=[0, WINDOW_S, lo - pad, hi + pad], aspect="auto",
                      cmap=CAM_CMAP, vmin=0, vmax=1)
            ax.plot(t, y, color="black", lw=0.7)
            ax.set_ylim(lo - pad, hi + pad)
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel(PANELS[i], fontsize=8)
        ax = axes[-1, j]
        ax.fill_between(t, cam, color="tab:red", alpha=0.45)
        ax.plot(t, cam, color="darkred", lw=0.8)
        ax.set_ylim(0, 1.05)
        ax.tick_params(labelsize=7)
        ax.set_xlim(0, WINDOW_S)
        ax.set_xlabel("seconds into the window", fontsize=8)
        if j == 0:
            ax.set_ylabel("Grad-CAM (0-1)", fontsize=8)
        axes[0, j].set_title(item["title"], fontsize=9)
    fig.suptitle("Grad-CAM: red = seconds that pushed the model toward the explained class "
                 "(1 = strongest second in the window)", fontsize=10)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject")
    ap.add_argument("--t", type=int, help="window number (with --subject)")
    ap.add_argument("--class", dest="cls", help="class name to explain (default: the model's prediction)")
    args = ap.parse_args()
    ensure_dirs()
    if not (DEEP_MODEL_PATH.exists() and RAW_NPZ.exists()):
        raise SystemExit("No deep model yet. Run: python -m src.train_deep")

    model, mean, std, info = dm.load_bundle(DEEP_MODEL_PATH)
    class_names = info["class_names"]
    raw = np.load(RAW_NPZ, allow_pickle=False)
    X, y, subjects, ts = raw["X"], raw["y"], raw["subject"], raw["t"]
    if str(raw["dataset"]) != json.loads(DATASET_INFO.read_text())["name"]:
        raise SystemExit("data/raw_windows.npz does not match data/features.csv; rebuild one of them.")

    if args.subject is not None and args.t is not None:
        hit = np.where((subjects == args.subject) & (ts == args.t))[0]
        if len(hit) == 0:
            raise SystemExit(f"No raw window for subject {args.subject}, t={args.t}")
        cls = class_names.index(args.cls) if args.cls else None
        item = explain_window(model, mean, std, X[hit[0]], cls, class_names, f"{args.subject} t={args.t}")
        out = REPORT_DIR / f"gradcam_{args.subject}_t{args.t}.png"
        items = [item]
    else:
        proba = dm.predict_proba(model, dm.normalize(dm.preprocess(X), mean, std))
        items = []
        for c, name in enumerate(class_names):  # the window the model is most sure about, per class
            idx = np.where(y == c)[0]
            best = idx[proba[idx, c].argmax()]
            items.append(explain_window(model, mean, std, X[best], c, class_names,
                                        f"true {name}: {subjects[best]} t={ts[best]}"))
        out = REPORT_DIR / "gradcam_examples.png"

    fig = plot_gradcam(items)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    for it in items:
        top = np.argsort(it["cam"])[::-1][:1]
        print(f"{it['title'].splitlines()[0]}: strongest at about {top[0] / RAW_FS:.0f}s")
    print(f"Saved {out.relative_to(out.parent.parent)}  (windows come from the training data)")


if __name__ == "__main__":
    main()
