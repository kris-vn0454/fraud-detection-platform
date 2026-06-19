"""
Production model performance tracker.
Logs batch scoring results over time and flags performance degradation.
"""

import pandas as pd
import numpy as np
import json
import os
import logging
from datetime import datetime
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

logger = logging.getLogger(__name__)

PERFORMANCE_LOG = "reports/monitoring/performance_log.jsonl"


def score_batch(model, X: np.ndarray, y_true: np.ndarray,
                threshold: float = 0.5,
                batch_id: str = None) -> dict:
    """Score a batch and return metrics dict with timestamp."""
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    record = {
        "batch_id": batch_id or datetime.now().strftime("%Y%m%d_%H%M%S"),
        "timestamp": datetime.now().isoformat(),
        "n_samples": len(y_true),
        "n_fraud_true": int(y_true.sum()),
        "n_fraud_predicted": int(preds.sum()),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
    }
    _append_log(record)
    return record


def _append_log(record: dict) -> None:
    os.makedirs(os.path.dirname(PERFORMANCE_LOG), exist_ok=True)
    with open(PERFORMANCE_LOG, "a") as f:
        f.write(json.dumps(record) + "\n")


def load_performance_log() -> pd.DataFrame:
    if not os.path.exists(PERFORMANCE_LOG):
        return pd.DataFrame()
    rows = []
    with open(PERFORMANCE_LOG) as f:
        for line in f:
            rows.append(json.loads(line.strip()))
    return pd.DataFrame(rows)


def check_performance_degradation(baseline_roc_auc: float,
                                   drop_threshold: float = 0.05) -> bool:
    """Alert if recent ROC-AUC drops more than threshold vs baseline."""
    log = load_performance_log()
    if log.empty or len(log) < 2:
        return False
    recent_auc = log.tail(5)["roc_auc"].mean()
    degraded = (baseline_roc_auc - recent_auc) >= drop_threshold
    if degraded:
        logger.warning(
            f"Performance degradation: baseline={baseline_roc_auc:.4f}, "
            f"recent={recent_auc:.4f}, drop={baseline_roc_auc - recent_auc:.4f}"
        )
    return degraded
