"""
Feature pipeline orchestrator.
Runs all four feature engineering modules and persists the result
to the SQLite feature store.
"""

import pandas as pd
import numpy as np
import sqlite3
import yaml
import logging
import os

from src.features.behavioral import build_behavioral_features
from src.features.transactional import build_transactional_features
from src.features.temporal import build_temporal_features
from src.features.geolocation import build_geolocation_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# PCA features passed through as-is from Kaggle dataset
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]

FEATURE_COLUMNS = (
    PCA_FEATURES
    + ["Amount", "amount_log", "amount_z_score", "merchant_risk_score",
       "merchant_category_enc", "card_not_present", "is_high_value",
       "is_round_amount", "txn_count_1h", "txn_count_6h", "txn_count_24h",
       "txn_count_168h", "spend_sum_1h", "spend_sum_24h",
       "cust_avg_amount", "cust_std_amount", "time_since_last_txn",
       "hour_sin", "hour_cos", "dow_sin", "dow_cos",
       "is_unusual_hour", "is_weekend",
       "is_cross_city", "dist_from_home_km", "is_high_distance",
       "location_risk_score"]
)

TARGET = "Class"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Building behavioral features...")
    df = build_behavioral_features(df)

    logger.info("Building transactional features...")
    df = build_transactional_features(df)

    logger.info("Building temporal features...")
    df = build_temporal_features(df)

    logger.info("Building geolocation features...")
    df = build_geolocation_features(df)

    logger.info(f"Feature engineering complete. Shape: {df.shape}")
    return df


def get_feature_matrix(df: pd.DataFrame):
    """Return X (features) and y (labels) for model training."""
    available = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[available].fillna(0)
    y = df[TARGET]
    return X, y, available


def save_to_feature_store(df: pd.DataFrame, db_path: str) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    con = sqlite3.connect(db_path)
    df.to_sql("features", con, if_exists="replace", index=False)
    con.close()
    logger.info(f"Features saved to feature store: {db_path}")


def load_from_feature_store(db_path: str) -> pd.DataFrame:
    con = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM features", con)
    con.close()
    return df


def run_feature_pipeline(config_path: str = "config/config.yaml") -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    logger.info("Loading raw CSV for feature engineering...")
    df = pd.read_csv(cfg["paths"]["raw_data"])

    df = build_features(df)

    save_to_feature_store(df, cfg["paths"]["feature_store"])
    logger.info("Feature pipeline complete.")


if __name__ == "__main__":
    run_feature_pipeline()
