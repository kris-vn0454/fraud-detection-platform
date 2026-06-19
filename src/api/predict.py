"""
Prediction logic: feature engineering on a single transaction
and model inference with SHAP explanation.
"""

import numpy as np
import pandas as pd
import pickle
import os
from datetime import datetime

from src.features.behavioral import (avg_transaction_amount, amount_deviation,
                                      time_since_last_transaction)
from src.features.transactional import build_transactional_features
from src.features.temporal import build_temporal_features
from src.features.geolocation import build_geolocation_features
from src.evaluation.explainability import explain_single_transaction

_model_cache = {}


def load_model(model_path: str = "models/best_model.pkl") -> dict:
    if "model" not in _model_cache:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run training first."
            )
        with open(model_path, "rb") as f:
            _model_cache["model"] = pickle.load(f)
    return _model_cache["model"]


def load_explainer(explainer_path: str = "models/shap_explainer.pkl"):
    if "explainer" not in _model_cache:
        if not os.path.exists(explainer_path):
            return None
        with open(explainer_path, "rb") as f:
            _model_cache["explainer"] = pickle.load(f)
    return _model_cache["explainer"]


def transaction_to_dataframe(txn: dict) -> pd.DataFrame:
    """Convert a raw transaction dict to a one-row DataFrame."""
    row = {
        "Time": 0.0,
        "Amount": txn["amount"],
        "customer_id": txn["customer_id"],
        "merchant_id": txn["merchant_id"],
        "merchant_category": txn["merchant_category"],
        "home_city": txn["home_city"],
        "transaction_city": txn["transaction_city"],
        "card_type": txn["card_type"],
        "card_present": txn["card_present"],
        "timestamp": txn["timestamp"],
        # PCA features default to 0 (real deployment would have these from upstream)
        **{f"V{i}": 0.0 for i in range(1, 29)},
        # Stub behavioral fields
        "cust_avg_amount": txn["amount"],
        "cust_std_amount": 0.0,
        "txn_count_1h": 1, "txn_count_6h": 1,
        "txn_count_24h": 1, "txn_count_168h": 1,
        "spend_sum_1h": txn["amount"], "spend_sum_24h": txn["amount"],
        "time_since_last_txn": 3600.0,
        "Class": 0
    }
    return pd.DataFrame([row])


def predict_transaction(txn: dict, model_bundle: dict) -> dict:
    model = model_bundle["model"]
    threshold = model_bundle["threshold"]
    feature_cols = model_bundle["feature_cols"]
    scaler = model_bundle.get("scaler")

    df = transaction_to_dataframe(txn)
    df = build_transactional_features(df)
    df = build_temporal_features(df)
    df = build_geolocation_features(df)
    df = amount_deviation(df)

    available = [c for c in feature_cols if c in df.columns]
    X = df[available].fillna(0).values

    if scaler is not None:
        X = scaler.transform(X)

    prob = float(model.predict_proba(X)[0, 1])
    predicted = prob >= threshold

    if prob < 0.3:
        risk = "LOW"
    elif prob < 0.5:
        risk = "MEDIUM"
    elif prob < 0.75:
        risk = "HIGH"
    else:
        risk = "CRITICAL"

    shap_drivers = []
    explainer = load_explainer()
    if explainer is not None:
        try:
            explanation = explain_single_transaction(explainer, X[0], available)
            shap_drivers = explanation["top_drivers"]
        except Exception:
            pass

    return {
        "fraud_probability": round(prob, 4),
        "fraud_predicted": bool(predicted),
        "risk_level": risk,
        "decision_threshold": threshold,
        "top_shap_drivers": shap_drivers,
        "feature_values": dict(zip(available, X[0].tolist())),
    }
