"""SHAP explanations: which signals push a prediction toward stress?

Run:  python -m src.explain     (saves reports/shap_summary.png)
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from .config import (FEATURE_COLUMNS, FEATURES, FEATURES_CSV, META_PATH, MODEL_PATH,
                     REPORT_DIR, ensure_dirs)

FEATURE_LABELS = [FEATURES[c] for c in FEATURE_COLUMNS]


def build_explainer(model, background):
    """Fast exact TreeExplainer for tree models, model-agnostic explainer for the rest."""
    if isinstance(model, (RandomForestClassifier, XGBClassifier)):
        return shap.TreeExplainer(model)
    background = background.iloc[:100]  # 100 reference rows is plenty and keeps it fast
    masker = shap.maskers.Independent(background, max_samples=len(background))
    return shap.Explainer(model.predict_proba, masker)


def explain(explainer, X):
    """Explanation with values shaped (rows, features, classes)."""
    if isinstance(explainer, shap.TreeExplainer):
        return explainer(X, check_additivity=False)
    return explainer(X)


def class_explanation(exp, class_idx, labels=FEATURE_LABELS):
    """Slice out the SHAP values that push toward one class."""
    values, base = exp.values, exp.base_values
    if values.ndim == 3:
        values, base = values[:, :, class_idx], base[:, class_idx]
    elif class_idx == 0:  # binary models only explain class 1
        values, base = -values, -base
    return shap.Explanation(values=values, base_values=base, data=exp.data, feature_names=labels)


def main():
    ensure_dirs()
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text())
    df = pd.read_csv(FEATURES_CSV)
    sample = df[FEATURE_COLUMNS].sample(min(150, len(df)), random_state=0)
    stress = meta["stress_class"]

    exp = class_explanation(explain(build_explainer(model, sample), sample), stress)
    importance = pd.Series(np.abs(exp.values).mean(axis=0), index=FEATURE_LABELS).sort_values(ascending=False)
    print(f"Mean |SHAP| toward '{meta['class_names'][stress]}' ({meta['best_model']}):")
    print(importance.round(3).to_string())

    plt.figure()
    shap.plots.beeswarm(exp, show=False, max_display=len(FEATURE_COLUMNS))
    plt.title(f"What pushes the model toward '{meta['class_names'][stress]}'")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "shap_summary.png", dpi=150)
    plt.close()
    print("\nSaved reports/shap_summary.png")


if __name__ == "__main__":
    main()
