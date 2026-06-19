"""
Behavioral feature engineering.
Computes rolling transaction velocity, spend patterns, and deviation metrics
per customer using time-window aggregations.
"""

import pandas as pd
import numpy as np


def _sort_by_customer_time(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["customer_id", "timestamp"]).reset_index(drop=True)


def transaction_velocity(df: pd.DataFrame,
                          windows_hours: list = [1, 6, 24, 168]) -> pd.DataFrame:
    """Count of transactions per customer in rolling time windows."""
    df = _sort_by_customer_time(df)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp_dt")

    for h in windows_hours:
        col = f"txn_count_{h}h"
        df[col] = (
            df.groupby("customer_id")["Amount"]
            .transform(lambda x: x.rolling(f"{h}h").count())
            .fillna(1)
        )

    df = df.reset_index()
    df = df.drop(columns=["timestamp_dt"], errors="ignore")
    return df


def spend_velocity(df: pd.DataFrame,
                   windows_hours: list = [1, 6, 24, 168]) -> pd.DataFrame:
    """Total spend per customer in rolling time windows."""
    df = _sort_by_customer_time(df)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp_dt")

    for h in windows_hours:
        col = f"spend_sum_{h}h"
        df[col] = (
            df.groupby("customer_id")["Amount"]
            .transform(lambda x: x.rolling(f"{h}h").sum())
            .fillna(df["Amount"])
        )

    df = df.reset_index()
    df = df.drop(columns=["timestamp_dt"], errors="ignore")
    return df


def avg_transaction_amount(df: pd.DataFrame) -> pd.DataFrame:
    """Customer's historical average and std transaction amount."""
    stats = (
        df.groupby("customer_id")["Amount"]
        .agg(cust_avg_amount="mean", cust_std_amount="std")
        .reset_index()
    )
    stats["cust_std_amount"] = stats["cust_std_amount"].fillna(0)
    return df.merge(stats, on="customer_id", how="left")


def amount_deviation(df: pd.DataFrame) -> pd.DataFrame:
    """Z-score of current transaction vs customer's own average."""
    if "cust_avg_amount" not in df.columns:
        df = avg_transaction_amount(df)
    df["amount_z_score"] = np.where(
        df["cust_std_amount"] > 0,
        (df["Amount"] - df["cust_avg_amount"]) / df["cust_std_amount"],
        0.0
    )
    return df


def time_since_last_transaction(df: pd.DataFrame) -> pd.DataFrame:
    """Seconds elapsed since the customer's previous transaction."""
    df = _sort_by_customer_time(df)
    df["prev_time"] = df.groupby("customer_id")["Time"].shift(1)
    df["time_since_last_txn"] = (df["Time"] - df["prev_time"]).fillna(df["Time"])
    df = df.drop(columns=["prev_time"])
    return df


def build_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    df = transaction_velocity(df)
    df = spend_velocity(df)
    df = avg_transaction_amount(df)
    df = amount_deviation(df)
    df = time_since_last_transaction(df)
    return df
