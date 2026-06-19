"""
Unified model training script.
Trains Logistic Regression, Random Forest, XGBoost, and Gradient Boosting
across four imbalance strategies. Every run is tracked in MLflow.
"""

import os
import yaml
import logging
import pickle
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features.pipeline import load_from_feature_store, get_feature_matrix
from src.models.imbalance import (apply_smote, apply_undersampling,
                                   get_class_weights, tune_threshold)
from src.evaluation.metrics import evaluate_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def get_models(cfg: dict, class_weights: dict) -> dict:
    mc = cfg["models"]
    return {
        "logistic_regression": LogisticRegression(
            **mc["logistic_regression"], class_weight="balanced"
        ),
        "random_forest": RandomForestClassifier(
            **mc["random_forest"], class_weight="balanced", n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            **mc["xgboost"],
            scale_pos_weight=class_weights.get(0, 1) / class_weights.get(1, 1),
            eval_metric="aucpr",
            verbosity=0,
        ),
        "gradient_boosting": GradientBoostingClassifier(**mc["gradient_boosting"]),
    }


def _prepare_data(X_train, y_train, strategy: str):
    """Apply imbalance strategy and return resampled X, y."""
    if strategy == "smote":
        return apply_smote(X_train, y_train)
    elif strategy == "undersample":
        return apply_undersampling(X_train, y_train)
    else:
        return X_train, y_train


def train_single(model_name: str, model, X_train, y_train,
                 X_val, y_val, strategy: str, cfg: dict) -> dict:
    """Train one model with one imbalance strategy; log everything to MLflow."""

    X_tr, y_tr = _prepare_data(X_train, y_train, strategy)

    with mlflow.start_run(run_name=f"{model_name}__{strategy}", nested=True):
        mlflow.set_tag("model", model_name)
        mlflow.set_tag("strategy", strategy)
        mlflow.log_params({
            "model": model_name,
            "imbalance_strategy": strategy,
            "train_size": len(y_tr),
            "fraud_rate_train": float(y_tr.mean()),
        })

        model.fit(X_tr, y_tr)

        threshold = 0.5
        if strategy == "threshold":
            threshold = tune_threshold(model, X_val, y_val,
                                       cfg["evaluation"]["optimize_threshold_for"])
            mlflow.log_metric("optimal_threshold", threshold)

        metrics = evaluate_model(model, X_val, y_val, threshold=threshold)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path=f"{model_name}_{strategy}")

        logger.info(f"  {model_name} [{strategy}] → "
                    f"ROC-AUC={metrics['roc_auc']:.4f}  "
                    f"F1={metrics['f1']:.4f}  "
                    f"Recall={metrics['recall']:.4f}")

        return {
            "model": model,
            "model_name": model_name,
            "strategy": strategy,
            "threshold": threshold,
            "metrics": metrics,
        }


def run_training(config_path: str = "config/config.yaml") -> list:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    mlflow.set_tracking_uri(cfg["paths"]["mlflow_uri"])
    mlflow.set_experiment("fraud-detection")

    logger.info("Loading feature store...")
    df = load_from_feature_store(cfg["paths"]["feature_store"])
    X, y, feature_cols = get_feature_matrix(df)

    # Train / val split (stratified)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg["data"]["test_size"],
        stratify=y,
        random_state=cfg["data"]["random_state"]
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=cfg["data"]["val_size"],
        stratify=y_train,
        random_state=cfg["data"]["random_state"]
    )

    # Scale for Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    class_weights = get_class_weights(y_train.values)
    models = get_models(cfg, class_weights)
    strategies = ["smote", "undersample", "weighted", "threshold"]

    results = []
    with mlflow.start_run(run_name="fraud_detection_experiment"):
        mlflow.log_param("n_features", len(feature_cols))
        mlflow.log_param("train_samples", len(y_train))
        mlflow.log_param("fraud_rate", float(y_train.mean()))

        for model_name, model in models.items():
            logger.info(f"\n{'='*50}")
            logger.info(f"Training: {model_name}")

            # Logistic Regression needs scaled data
            Xtr = X_train_scaled if model_name == "logistic_regression" else X_train.values
            Xv = X_val_scaled if model_name == "logistic_regression" else X_val.values

            for strategy in strategies:
                logger.info(f"  Strategy: {strategy}")
                import copy
                m = copy.deepcopy(model)
                result = train_single(model_name, m, Xtr, y_train.values,
                                      Xv, y_val.values, strategy, cfg)
                result["feature_cols"] = feature_cols
                result["scaler"] = scaler if model_name == "logistic_regression" else None
                results.append(result)

    # Save best model
    best = max(results, key=lambda r: r["metrics"]["roc_auc"])
    logger.info(f"\nBest model: {best['model_name']} [{best['strategy']}] "
                f"ROC-AUC={best['metrics']['roc_auc']:.4f}")

    os.makedirs("models", exist_ok=True)
    with open("models/best_model.pkl", "wb") as f:
        pickle.dump(best, f)
    with open("models/feature_cols.pkl", "wb") as f:
        pickle.dump(feature_cols, f)

    logger.info("Training complete. Best model saved to models/best_model.pkl")
    return results


if __name__ == "__main__":
    run_training()
