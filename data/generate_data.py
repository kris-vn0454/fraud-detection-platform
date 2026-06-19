"""
Synthetic credit card fraud dataset generator.
Produces a dataset matching the Kaggle Credit Card Fraud Detection schema
(V1–V28 PCA features, Time, Amount, Class) and enriches it with
behavioral, temporal, and geolocation fields for feature engineering.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os
import yaml

random.seed(42)
np.random.seed(42)

MERCHANT_CATEGORIES = [
    "grocery", "fuel", "restaurant", "retail", "online_shopping",
    "travel", "entertainment", "healthcare", "utilities", "online_gambling",
    "crypto", "wire_transfer", "atm_withdrawal", "subscription", "education"
]

CITIES = [
    "New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
    "Philadelphia", "San Antonio", "San Diego", "Dallas", "San Jose",
    "Austin", "Jacksonville", "Fort Worth", "Columbus", "Charlotte"
]

CARD_TYPES = ["visa", "mastercard", "amex", "discover"]


def _pca_features(n: int, fraud_mask: np.ndarray) -> pd.DataFrame:
    """Generate V1–V28 PCA-like features with fraud separation."""
    data = {}
    for i in range(1, 29):
        legit = np.random.normal(0, 1, n)
        fraud_shift = np.random.uniform(-3, 3)
        legit[fraud_mask] += fraud_shift
        data[f"V{i}"] = legit
    return pd.DataFrame(data)


def generate_dataset(n_transactions: int = 284807,
                     fraud_rate: float = 0.0172,
                     output_path: str = "data/raw/creditcard.csv") -> pd.DataFrame:

    n_fraud = int(n_transactions * fraud_rate)
    n_legit = n_transactions - n_fraud

    fraud_mask = np.zeros(n_transactions, dtype=bool)
    fraud_indices = np.random.choice(n_transactions, n_fraud, replace=False)
    fraud_mask[fraud_indices] = True

    # Time: seconds elapsed over 48h (two-day observation window)
    time_col = np.sort(np.random.uniform(0, 172800, n_transactions))

    # Amount: log-normal, fraud transactions skewed to higher amounts
    amount_legit = np.random.lognormal(3.5, 1.2, n_legit)
    amount_fraud = np.random.lognormal(4.5, 1.5, n_fraud)
    amount = np.empty(n_transactions)
    amount[~fraud_mask] = amount_legit
    amount[fraud_mask] = amount_fraud
    amount = np.round(np.clip(amount, 0.5, 25000), 2)

    pca_df = _pca_features(n_transactions, fraud_mask)

    # Enrichment fields (not in original Kaggle dataset — added for feature engineering)
    base_time = datetime(2023, 1, 1)
    timestamps = [base_time + timedelta(seconds=int(t)) for t in time_col]

    customer_ids = [f"CUST_{np.random.randint(1000, 9999)}" for _ in range(n_transactions)]
    merchant_ids = [f"MERCH_{np.random.randint(100, 999)}" for _ in range(n_transactions)]

    # Fraud transactions more likely to hit high-risk merchant categories
    merchant_cats = []
    for is_fraud in fraud_mask:
        if is_fraud:
            merchant_cats.append(np.random.choice(
                ["online_gambling", "crypto", "wire_transfer", "online_shopping", "atm_withdrawal"],
                p=[0.25, 0.25, 0.20, 0.20, 0.10]
            ))
        else:
            merchant_cats.append(np.random.choice(MERCHANT_CATEGORIES))

    home_cities = [random.choice(CITIES) for _ in range(n_transactions)]
    transaction_cities = []
    for i, is_fraud in enumerate(fraud_mask):
        if is_fraud and np.random.rand() < 0.6:
            # Fraud: 60% chance of different city
            other = [c for c in CITIES if c != home_cities[i]]
            transaction_cities.append(random.choice(other))
        else:
            transaction_cities.append(home_cities[i])

    card_types = np.random.choice(CARD_TYPES, n_transactions, p=[0.45, 0.35, 0.12, 0.08])
    card_present = np.where(fraud_mask,
                            np.random.choice([0, 1], n_transactions, p=[0.65, 0.35]),
                            np.random.choice([0, 1], n_transactions, p=[0.15, 0.85]))

    df = pd.DataFrame({
        "Time": time_col,
        "Amount": amount,
        "customer_id": customer_ids,
        "merchant_id": merchant_ids,
        "merchant_category": merchant_cats,
        "home_city": home_cities,
        "transaction_city": transaction_cities,
        "card_type": card_types,
        "card_present": card_present,
        "timestamp": timestamps,
        "Class": fraud_mask.astype(int)
    })

    df = pd.concat([df, pca_df], axis=1)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset generated: {len(df):,} rows | Fraud: {n_fraud:,} ({fraud_rate*100:.2f}%)")
    print(f"Saved to: {output_path}")
    return df


if __name__ == "__main__":
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)
    generate_dataset(
        n_transactions=cfg["data"]["n_synthetic_rows"],
        fraud_rate=cfg["data"]["fraud_rate"],
        output_path=cfg["paths"]["raw_data"]
    )
