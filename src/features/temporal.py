"""
Temporal feature engineering.
Hour/day/weekend flags, unusual-hour detection, and cyclic time encoding.
"""

import pandas as pd
import numpy as np

HIGH_RISK_HOURS = list(range(0, 6))   # midnight to 5 AM


def extract_time_components(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["timestamp"])
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek      # 0=Monday … 6=Sunday
    df["day_of_month"] = ts.dt.day
    df["month"] = ts.dt.month
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    return df


def unusual_hour_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Transactions between midnight and 5 AM are statistically higher risk."""
    df["is_unusual_hour"] = df["hour"].isin(HIGH_RISK_HOURS).astype(int)
    return df


def cyclic_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """Encode hour and day-of-week as sin/cos to preserve cyclical nature."""
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    return df


def seconds_to_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Derive hour-of-day from the raw 'Time' column (seconds since first txn)."""
    if "hour" not in df.columns:
        df["hour"] = (df["Time"] // 3600 % 24).astype(int)
    return df


def build_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    if "timestamp" in df.columns and pd.api.types.is_datetime64_any_dtype(
        pd.to_datetime(df["timestamp"], errors="coerce")
    ):
        df = extract_time_components(df)
    else:
        df = seconds_to_hour(df)
        df["day_of_week"] = 0
        df["is_weekend"] = 0

    df = unusual_hour_flag(df)
    df = cyclic_encoding(df)
    return df
