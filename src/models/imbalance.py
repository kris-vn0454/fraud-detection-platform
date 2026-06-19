"""
Class imbalance handling strategies.
SMOTE, random undersampling, class weights, and threshold tuning.
"""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.utils.class_weight import compute_class_weight


def apply_smote(X: np.ndarray, y: np.ndarray, k_neighbors: int = 5,
                random_state: int = 42):
    """Oversample minority (fraud) class using SMOTE."""
    smote = SMOTE(k_neighbors=k_neighbors, random_state=random_state)
    X_res, y_res = smote.fit_resample(X, y)
    print(f"  SMOTE: {y.sum()} → {y_res.sum()} fraud samples")
    return X_res, y_res


def apply_undersampling(X: np.ndarray, y: np.ndarray,
                        sampling_strategy: float = 0.1,
                        random_state: int = 42):
    """Undersample majority (legit) class."""
    rus = RandomUnderSampler(sampling_strategy=sampling_strategy,
                             random_state=random_state)
    X_res, y_res = rus.fit_resample(X, y)
    print(f"  Undersampling: {len(y)} → {len(y_res)} total samples")
    return X_res, y_res


def get_class_weights(y: np.ndarray) -> dict:
    """Compute balanced class weights for weighted-loss models."""
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    weight_dict = dict(zip(classes, weights))
    print(f"  Class weights: {weight_dict}")
    return weight_dict


def tune_threshold(model, X_val: np.ndarray, y_val: np.ndarray,
                   metric: str = "f1") -> float:
    """
    Find the probability threshold that maximises the chosen metric.
    Returns the optimal threshold value.
    """
    from sklearn.metrics import f1_score, precision_score, recall_score

    probs = model.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.1, 0.9, 81)
    best_score, best_thresh = -1, 0.5

    metric_fn = {"f1": f1_score, "precision": precision_score,
                 "recall": recall_score}[metric]

    for t in thresholds:
        preds = (probs >= t).astype(int)
        score = metric_fn(y_val, preds, zero_division=0)
        if score > best_score:
            best_score, best_thresh = score, t

    print(f"  Optimal threshold ({metric}={best_score:.4f}): {best_thresh:.2f}")
    return best_thresh


STRATEGIES = {
    "smote": apply_smote,
    "undersample": apply_undersampling,
    "weighted": None,         # handled via model param
    "threshold": None,        # handled post-training
}
