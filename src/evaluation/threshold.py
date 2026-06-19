"""
Threshold analysis: plot F1, Precision, Recall vs decision threshold
and identify the optimal operating point.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import os
from sklearn.metrics import f1_score, precision_score, recall_score


def threshold_sweep(model, X: np.ndarray, y: np.ndarray,
                    n_points: int = 81) -> dict:
    probs = model.predict_proba(X)[:, 1]
    thresholds = np.linspace(0.05, 0.95, n_points)

    f1s, precisions, recalls = [], [], []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        f1s.append(f1_score(y, preds, zero_division=0))
        precisions.append(precision_score(y, preds, zero_division=0))
        recalls.append(recall_score(y, preds, zero_division=0))

    best_idx = int(np.argmax(f1s))
    return {
        "thresholds": thresholds,
        "f1": np.array(f1s),
        "precision": np.array(precisions),
        "recall": np.array(recalls),
        "optimal_threshold": thresholds[best_idx],
        "best_f1": f1s[best_idx],
    }


def plot_threshold_analysis(sweep: dict,
                             save_path: str = "reports/threshold_analysis.png") -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(sweep["thresholds"], sweep["f1"], label="F1", color="steelblue", lw=2)
    ax.plot(sweep["thresholds"], sweep["precision"], label="Precision",
            color="darkorange", lw=2)
    ax.plot(sweep["thresholds"], sweep["recall"], label="Recall",
            color="green", lw=2)

    opt = sweep["optimal_threshold"]
    ax.axvline(x=opt, color="red", linestyle="--",
               label=f"Optimal threshold = {opt:.2f}")

    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Precision / Recall / F1 vs Decision Threshold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Threshold analysis saved to {save_path}")
