"""
Transactional feature engineering.
Amount binning, merchant risk scoring, card-present flags,
and high-value transaction indicators.
"""

import pandas as pd
import numpy as np


MERCHANT_RISK_SCORES = {
    "grocery": 0.01,
    "fuel": 0.02,
    "restaurant": 0.02,
    "retail": 0.03,
    "online_shopping": 0.08,
    "travel": 0.05,
    "entertainment": 0.04,
    "healthcare": 0.02,
    "utilities": 0.01,
    "online_gambling": 0.35,
    "crypto": 0.40,
    "wire_transfer": 0.45,
    "atm_withdrawal": 0.20,
    "subscription": 0.05,
    "education": 0.02,
    "unknown": 0.10,
}

AMOUNT_BINS = [0, 10, 50, 200, 1000, float("inf")]
AMOUNT_LABELS = ["micro", "small", "medium", "large", "very_large"]


def amount_bin(df: pd.DataFrame) -> pd.DataFrame:
    df["amount_bin"] = pd.cut(
        df["Amount"],
        bins=AMOUNT_BINS,
        labels=AMOUNT_LABELS,
        right=True
    ).astype(str)
    return df


def merchant_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    df["merchant_risk_score"] = (
        df["merchant_category"]
        .map(MERCHANT_RISK_SCORES)
        .fillna(0.10)
    )
    return df


def card_not_present_flag(df: pd.DataFrame) -> pd.DataFrame:
    """1 if card was not physically present (online/phone transaction)."""
    df["card_not_present"] = (1 - df["card_present"]).astype(int)
    return df


def high_value_flag(df: pd.DataFrame,
                    threshold: float = 1000.0) -> pd.DataFrame:
    df["is_high_value"] = (df["Amount"] >= threshold).astype(int)
    return df


def round_amount_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Round-number amounts are common in fraud (e.g., $100.00, $500.00)."""
    df["is_round_amount"] = (df["Amount"] % 10 == 0).astype(int)
    return df


def amount_log(df: pd.DataFrame) -> pd.DataFrame:
    df["amount_log"] = np.log1p(df["Amount"])
    return df


def merchant_category_encoded(df: pd.DataFrame) -> pd.DataFrame:
    """Label encode merchant category for model input."""
    categories = sorted(MERCHANT_RISK_SCORES.keys())
    cat_map = {c: i for i, c in enumerate(categories)}
    df["merchant_category_enc"] = (
        df["merchant_category"]
        .map(cat_map)
        .fillna(len(categories))
        .astype(int)
    )
    return df


def build_transactional_features(df: pd.DataFrame) -> pd.DataFrame:
    df = amount_bin(df)
    df = merchant_risk_score(df)
    df = card_not_present_flag(df)
    df = high_value_flag(df)
    df = round_amount_flag(df)
    df = amount_log(df)
    df = merchant_category_encoded(df)
    return df
