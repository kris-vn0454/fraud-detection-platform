"""
Geolocation feature engineering.
Cross-city flags, cross-border detection, and location-based risk signals.
"""

import pandas as pd
import numpy as np

# Rough lat/lon centroids for known cities (used for distance approximation)
CITY_COORDS = {
    "New York": (40.71, -74.01),
    "Los Angeles": (34.05, -118.24),
    "Chicago": (41.88, -87.63),
    "Houston": (29.76, -95.37),
    "Phoenix": (33.45, -112.07),
    "Philadelphia": (39.95, -75.16),
    "San Antonio": (29.42, -98.49),
    "San Diego": (32.72, -117.16),
    "Dallas": (32.78, -96.80),
    "San Jose": (37.34, -121.89),
    "Austin": (30.27, -97.74),
    "Jacksonville": (30.33, -81.66),
    "Fort Worth": (32.72, -97.32),
    "Columbus": (39.96, -82.99),
    "Charlotte": (35.23, -80.84),
    "unknown": (39.50, -98.35),   # geographic center of US as fallback
}


def _haversine(lat1, lon1, lat2, lon2):
    """Approximate distance in km between two lat/lon points."""
    R = 6371
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def cross_city_flag(df: pd.DataFrame) -> pd.DataFrame:
    """1 if transaction city differs from customer's home city."""
    df["is_cross_city"] = (
        df["transaction_city"].fillna("unknown") != df["home_city"].fillna("unknown")
    ).astype(int)
    return df


def distance_from_home(df: pd.DataFrame) -> pd.DataFrame:
    """Approximate km between home city and transaction city."""
    def _dist(row):
        home = CITY_COORDS.get(row["home_city"], CITY_COORDS["unknown"])
        txn = CITY_COORDS.get(row["transaction_city"], CITY_COORDS["unknown"])
        return _haversine(home[0], home[1], txn[0], txn[1])

    df["dist_from_home_km"] = df.apply(_dist, axis=1)
    return df


def high_distance_flag(df: pd.DataFrame, threshold_km: float = 500) -> pd.DataFrame:
    """Flag transactions more than threshold km from home city."""
    if "dist_from_home_km" not in df.columns:
        df = distance_from_home(df)
    df["is_high_distance"] = (df["dist_from_home_km"] >= threshold_km).astype(int)
    return df


def location_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """Composite location risk: cross-city + distance-scaled score."""
    if "dist_from_home_km" not in df.columns:
        df = distance_from_home(df)
    df["location_risk_score"] = (
        df["is_cross_city"] * 0.4 +
        np.clip(df["dist_from_home_km"] / 3000, 0, 1) * 0.6
    )
    return df


def build_geolocation_features(df: pd.DataFrame) -> pd.DataFrame:
    df = cross_city_flag(df)
    df = distance_from_home(df)
    df = high_distance_flag(df)
    df = location_risk_score(df)
    return df
