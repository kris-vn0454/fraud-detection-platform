"""
Model evaluation metrics: Precision, Recall, F1, ROC-AUC, PR-AUC,
confusion matrix, and Precision-Recall curve plotting.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import os
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    precision_recall_curve, roc_curve
)


def evaluate_model(model, X: np.ndarray, y: np.ndarray,
                   threshold: float = 0.5) -> dict:
    """Return a flat metrics dict suitable for MLflow logging."""
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    return {
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
        "roc_auc": roc_auc_score(y, probs),
        "pr_auc": average_precision_score(y, probs),
        "threshold": threshold,
    }


def print_classification_report(model, X: np.ndarray, y: np.ndarray,
                                 threshold: float = 0.5) -> None:
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    print(classification_report(y, preds, target_names=["Legit", "Fraud"]))


def plot_confusion_matrix(model, X: np.ndarray, y: np.ndarray,
                           threshold: float = 0.5,
                           save_path: str = "reports/confusion_matrix.png") -> None:
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y, preds)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Legit", "Fraud"],
                yticklabels=["Legit", "Fraud"], ax=ax)
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_precision_recall_curve(model, X: np.ndarray, y: np.ndarray,
                                 label: str = "Model",
                                 save_path: str = "reports/pr_curve.png") -> None:
    probs = model.predict_proba(X)[:, 1]
    precision, recall, _ = precision_recall_curve(y, probs)
    pr_auc = average_precision_score(y, probs)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, label=f"{label} (PR-AUC={pr_auc:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_roc_curve(model, X: np.ndarray, y: np.ndarray,
                   label: str = "Model",
                   save_path: str = "reports/roc_curve.png") -> None:
    probs = model.predict_proba(X)[:, 1]
    fpr, tpr, _ = roc_curve(y, probs)
    auc = roc_auc_score(y, probs)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def compare_models(results: list, save_path: str = "reports/model_comparison.png") -> None:
    """Bar chart comparing all model × strategy combinations."""
    labels = [f"{r['model_name']}\n[{r['strategy']}]" for r in results]
    metrics = ["roc_auc", "pr_auc", "f1", "recall", "precision"]

    x = np.arange(len(labels))
    width = 0.15

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(14, len(labels) * 1.5), 6))
    for i, m in enumerate(metrics):
        vals = [r["metrics"][m] for r in results]
        ax.bar(x + i * width, vals, width, label=m.upper())

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model × Strategy Comparison")
    ax.legend(loc="lower right")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
