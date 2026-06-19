"""
Explainability with SHAP.
Global summary plots, local waterfall plots for individual predictions,
and SHAP value persistence for the RAG knowledge base.
"""

import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import os
import pickle
import json


def compute_shap_values(model, X: np.ndarray,
                         feature_names: list,
                         max_samples: int = 2000) -> shap.Explanation:
    """Compute SHAP values (tree explainer for tree-based models)."""
    sample = X[:max_samples] if len(X) > max_samples else X

    try:
        explainer = shap.TreeExplainer(model)
    except Exception:
        explainer = shap.KernelExplainer(model.predict_proba, shap.sample(sample, 100))

    shap_values = explainer(sample)
    return shap_values, explainer


def plot_summary(shap_values, feature_names: list,
                 save_path: str = "reports/shap_summary.png") -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values, feature_names=feature_names,
                      show=False, plot_size=None)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"SHAP summary saved to {save_path}")


def plot_waterfall(shap_values, idx: int,
                   save_path: str = "reports/shap_waterfall.png") -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values[idx], show=False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def get_top_features(shap_values, feature_names: list, n: int = 10) -> pd.DataFrame:
    """Return mean absolute SHAP importance for top-n features."""
    if hasattr(shap_values, "values"):
        vals = shap_values.values
        if vals.ndim == 3:     # multi-class: take fraud class
            vals = vals[:, :, 1]
    else:
        vals = shap_values

    importance = np.abs(vals).mean(axis=0)
    df = pd.DataFrame({"feature": feature_names, "importance": importance})
    return df.sort_values("importance", ascending=False).head(n).reset_index(drop=True)


def explain_single_transaction(explainer, X_row: np.ndarray,
                                feature_names: list,
                                threshold: float = 0.5) -> dict:
    """
    Generate a human-readable explanation dict for a single transaction.
    Used by the RAG pipeline to build natural language explanations.
    """
    shap_vals = explainer(X_row.reshape(1, -1))

    if hasattr(shap_vals, "values"):
        vals = shap_vals.values[0]
        base = float(shap_vals.base_values[0])
    else:
        vals = shap_vals[0]
        base = float(explainer.expected_value)

    feat_contributions = sorted(
        zip(feature_names, vals, X_row),
        key=lambda x: abs(x[1]),
        reverse=True
    )

    return {
        "base_value": base,
        "top_drivers": [
            {
                "feature": f,
                "shap_value": float(sv),
                "feature_value": float(fv),
                "direction": "increases fraud risk" if sv > 0 else "decreases fraud risk"
            }
            for f, sv, fv in feat_contributions[:10]
        ]
    }


def save_shap_explainer(explainer, path: str = "models/shap_explainer.pkl") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(explainer, f)


def load_shap_explainer(path: str = "models/shap_explainer.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)
