"""Train and compare models with subject-wise cross-validation, then save the best.

Subject-wise means every fold is tested on people the model has never seen.
Random row-level splits leak a person's own signature into training and give
inflated scores, which is the most common mistake in stress-detection projects.

Run:  python -m src.train
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import (DATASET_INFO, FEATURE_COLUMNS, FEATURES, FEATURES_CSV, HEART_FEATURES, HEART_META_PATH,
                     HEART_MODEL_PATH, META_PATH, MODEL_PATH, REPORT_DIR, ensure_dirs)

SEED = 42
BASELINE = "Majority-class baseline"


def get_models():
    return {
        BASELINE: DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.9,
                                 colsample_bytree=0.9, random_state=SEED, n_jobs=-1),
        "Neural Net (MLP)": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800, early_stopping=True, random_state=SEED)),
    }


def load_data():
    if not FEATURES_CSV.exists():
        print("No data/features.csv found - generating synthetic demo data.")
        from .synthetic_data import build
        build()
    return pd.read_csv(FEATURES_CSV), json.loads(DATASET_INFO.read_text())


def train_heart(df, groups, cv):
    """A smaller model that only sees heart rate and HRV, the signals a Bluetooth heart-rate band can give.

    It is weaker than the 11-signal model (it has less to go on), and its score is reported on its own.
    """
    X, y = df[HEART_FEATURES], df["label"].to_numpy()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    pred = cross_val_predict(model, X, y, groups=groups, cv=cv)
    acc, f1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
    joblib.dump(model.fit(X, y), HEART_MODEL_PATH)
    HEART_META_PATH.write_text(json.dumps({
        "model": "Logistic Regression (heart signals only)", "features": HEART_FEATURES,
        "cv_accuracy": float(acc), "cv_macro_f1": float(f1)}, indent=2))
    print(f"Heart-only model ({', '.join(HEART_FEATURES)}): accuracy {acc:.3f}, macro F1 {f1:.3f}")


def main():
    ensure_dirs()
    df, info = load_data()
    class_names, stress_class = info["class_names"], info["stress_class"]
    X, y, groups = df[FEATURE_COLUMNS], df["label"].to_numpy(), df["subject"]
    n_splits = min(5, groups.nunique())
    cv = GroupKFold(n_splits=n_splits)
    print(f"Dataset: {info['name']} | {len(df)} windows | {groups.nunique()} subjects | "
          f"{n_splits}-fold subject-wise CV\n")

    results, preds = [], {}
    for name, model in get_models().items():
        preds[name] = cross_val_predict(model, X, y, groups=groups, cv=cv)
        results.append({"model": name,
                        "accuracy": accuracy_score(y, preds[name]),
                        "macro_f1": f1_score(y, preds[name], average="macro")})
    res = pd.DataFrame(results)
    res.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    best = res[res["model"] != BASELINE].sort_values("macro_f1", ascending=False).iloc[0]
    best_name = best["model"]
    print(f"\nBest model: {best_name}\n")
    print(classification_report(y, preds[best_name], target_names=class_names, digits=3))

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ConfusionMatrixDisplay.from_predictions(y, preds[best_name], display_labels=class_names, ax=ax,
                                            normalize="true", cmap="Blues", values_format=".2f")
    ax.set_title(f"{best_name} - subject-wise CV")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    final = get_models()[best_name].fit(X, y)
    joblib.dump(final, MODEL_PATH)

    meta = {
        "dataset": info["name"],
        "class_names": class_names,
        "stress_class": stress_class,
        "features": FEATURE_COLUMNS,
        "feature_labels": FEATURES,
        "best_model": best_name,
        "cv_accuracy": float(best["accuracy"]),
        "cv_macro_f1": float(best["macro_f1"]),
        "n_windows": int(len(df)),
        "n_subjects": int(groups.nunique()),
        # [0.5th percentile, median, 99.5th percentile] - used for dashboard sliders
        "feature_ranges": {f: [float(X[f].quantile(0.005)), float(X[f].median()),
                               float(X[f].quantile(0.995))] for f in FEATURE_COLUMNS},
        # typical window per class - used for dashboard presets
        "class_medians": {str(k): v for k, v in
                          df.groupby("label")[FEATURE_COLUMNS].median().to_dict(orient="index").items()},
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"Saved model to {MODEL_PATH.name}, metadata to {META_PATH.name}, plots to reports/")
    train_heart(df, groups, cv)


if __name__ == "__main__":
    main()
