"""Train a 1D-CNN (or CNN-LSTM) on raw signal windows with subject-wise cross-validation.

Needs:  pip install -r requirements-deep.txt  and data/raw_windows.npz
(python -m src.synthetic_raw for the demo data, or wesad_loader --raw for WESAD).

Run:  python -m src.train_deep [--arch cnn|cnn_lstm] [--epochs 20] [--folds 5]
The result is added to reports/deep_results.csv so it sits next to the classic models.
"""
import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupKFold

from .config import (DATASET_INFO, DEEP_META_PATH, DEEP_MODEL_PATH, DEEP_RESULTS, RAW_NPZ,
                     REPORT_DIR, ensure_dirs)

try:
    from . import deep_model as dm
except ImportError:
    raise SystemExit("PyTorch is not installed. Run: pip install -r requirements-deep.txt")

NAMES = {"cnn": "1D-CNN (PyTorch, raw signal)", "cnn_lstm": "CNN-LSTM (PyTorch, raw signal)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=dm.ARCHS, default="cnn")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    ensure_dirs()

    info = json.loads(DATASET_INFO.read_text()) if DATASET_INFO.exists() else {"name": "synthetic"}
    if not RAW_NPZ.exists():
        if info["name"] != "synthetic":
            raise SystemExit("No data/raw_windows.npz. Build it with: "
                             "python -m src.wesad_loader --wesad-dir <path> --raw")
        print("No raw windows found - rendering synthetic demo signals.")
        from .synthetic_raw import build
        build()
        info = json.loads(DATASET_INFO.read_text())
    raw = np.load(RAW_NPZ, allow_pickle=False)
    if str(raw["dataset"]) != info["name"]:
        raise SystemExit(f"data/raw_windows.npz is from '{raw['dataset']}' but data/features.csv is from "
                         f"'{info['name']}'. Rebuild the raw windows for the dataset you want.")

    class_names = info["class_names"]
    X, y, groups = dm.preprocess(raw["X"]), raw["y"].astype(int), raw["subject"]
    n_classes, device, name = len(class_names), dm.get_device(), NAMES[args.arch]
    folds = min(args.folds, len(np.unique(groups)))
    print(f"{name} | dataset: {info['name']} | {len(y)} windows {X.shape[1:]} | {folds}-fold subject-wise CV "
          f"| {args.epochs} epochs | device: {device}\n")

    pred, start = np.zeros(len(y), dtype=int), time.time()
    for k, (tr, te) in enumerate(GroupKFold(n_splits=folds).split(X, y, groups), 1):
        model, mean, std = dm.train_model(X[tr], y[tr], n_classes, arch=args.arch, epochs=args.epochs,
                                          seed=args.seed, device=device)
        pred[te] = dm.predict_proba(model, dm.normalize(X[te], mean, std), device).argmax(axis=1)
        print(f"  fold {k}/{folds}: accuracy {accuracy_score(y[te], pred[te]):.3f}  "
              f"({time.time() - start:.0f}s elapsed)", flush=True)

    acc, f1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
    print(f"\n{name}: accuracy {acc:.3f}, macro F1 {f1:.3f}\n")
    print(classification_report(y, pred, target_names=class_names, digits=3))

    row = pd.DataFrame([{"model": name, "accuracy": acc, "macro_f1": f1}])
    if DEEP_RESULTS.exists():
        old = pd.read_csv(DEEP_RESULTS)
        row = pd.concat([old[old["model"] != name], row], ignore_index=True)
    row.to_csv(DEEP_RESULTS, index=False)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=class_names, ax=ax,
                                            normalize="true", cmap="Purples", values_format=".2f")
    ax.set_title(f"{name}\nsubject-wise CV", fontsize=10)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix_deep.png", dpi=150)
    plt.close(fig)

    classic = REPORT_DIR / "model_comparison.csv"
    if classic.exists():
        both = pd.concat([pd.read_csv(classic), row], ignore_index=True)
        print("All models (same subject-wise CV):")
        print(both.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\nTraining the final model on all subjects...")
    model, mean, std = dm.train_model(X, y, n_classes, arch=args.arch, epochs=args.epochs,
                                      seed=args.seed, device=device)
    dm.save_bundle(DEEP_MODEL_PATH, model, mean, std, n_classes, class_names)
    DEEP_META_PATH.write_text(json.dumps({
        "model": name, "arch": args.arch, "epochs": args.epochs, "dataset": info["name"],
        "cv_accuracy": float(acc), "cv_macro_f1": float(f1),
        "n_windows": int(len(y)), "n_subjects": int(len(np.unique(groups)))}, indent=2))
    print(f"Saved {DEEP_MODEL_PATH.name}, {DEEP_META_PATH.name} and reports/confusion_matrix_deep.png")


if __name__ == "__main__":
    main()
