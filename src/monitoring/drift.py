"""
Data drift and model performance monitoring using Evidently AI.
Generates HTML reports comparing reference (training) vs current (production) data.
"""

import pandas as pd
import os
import logging
from datetime import datetime

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ClassificationPreset
from evidently.metrics import (
    DatasetDriftMetric,
    DatasetMissingValuesMetric,
    ColumnDriftMetric,
)

logger = logging.getLogger(__name__)


def build_drift_report(reference_df: pd.DataFrame,
                        current_df: pd.DataFrame,
                        feature_cols: list,
                        save_dir: str = "reports/monitoring") -> str:
    """
    Compare reference vs current feature distributions.
    Saves an HTML report and returns the file path.
    """
    os.makedirs(save_dir, exist_ok=True)

    ref = reference_df[feature_cols].copy()
    cur = current_df[feature_cols].copy()

    report = Report(metrics=[
        DataDriftPreset(),
        DatasetMissingValuesMetric(),
    ])
    report.run(reference_data=ref, current_data=cur)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(save_dir, f"drift_report_{ts}.html")
    report.save_html(path)
    logger.info(f"Drift report saved: {path}")
    return path


def build_performance_report(reference_df: pd.DataFrame,
                              current_df: pd.DataFrame,
                              target_col: str = "Class",
                              prediction_col: str = "prediction",
                              save_dir: str = "reports/monitoring") -> str:
    """
    Compare model performance metrics between reference and current windows.
    """
    os.makedirs(save_dir, exist_ok=True)

    report = Report(metrics=[ClassificationPreset()])
    report.run(reference_data=reference_df, current_data=current_df,
               column_mapping=_column_mapping(target_col, prediction_col))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(save_dir, f"performance_report_{ts}.html")
    report.save_html(path)
    logger.info(f"Performance report saved: {path}")
    return path


def _column_mapping(target: str, prediction: str):
    from evidently import ColumnMapping
    cm = ColumnMapping()
    cm.target = target
    cm.prediction = prediction
    return cm


def check_drift_alert(reference_df: pd.DataFrame,
                       current_df: pd.DataFrame,
                       feature_cols: list,
                       threshold: float = 0.1) -> bool:
    """
    Quick drift check without generating full HTML report.
    Returns True if drift is detected above threshold.
    """
    report = Report(metrics=[DatasetDriftMetric(drift_share_threshold=threshold)])
    report.run(
        reference_data=reference_df[feature_cols],
        current_data=current_df[feature_cols]
    )
    result = report.as_dict()
    drift_detected = result["metrics"][0]["result"]["dataset_drift"]
    share_drifted = result["metrics"][0]["result"]["share_of_drifted_columns"]
    logger.info(f"Drift detected: {drift_detected} | Share drifted: {share_drifted:.2%}")
    return drift_detected


def run_monitoring_pipeline(config_path: str = "config/config.yaml") -> None:
    import yaml, pickle
    from src.features.pipeline import load_from_feature_store, get_feature_matrix

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    df = load_from_feature_store(cfg["paths"]["feature_store"])
    _, _, feature_cols = get_feature_matrix(df)

    # Simulate reference (first 80%) vs current (last 20%)
    split = int(len(df) * 0.8)
    reference_df = df.iloc[:split]
    current_df = df.iloc[split:]

    drift_report = build_drift_report(reference_df, current_df, feature_cols)
    print(f"Drift report: {drift_report}")

    drift_alert = check_drift_alert(reference_df, current_df, feature_cols)
    if drift_alert:
        print("ALERT: Significant data drift detected — consider model retraining.")


if __name__ == "__main__":
    run_monitoring_pipeline()
