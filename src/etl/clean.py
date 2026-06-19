"""PySpark data cleaning: null handling, deduplication, type casting, sanity checks."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import TimestampType
import logging

logger = logging.getLogger(__name__)


def drop_duplicates(df: DataFrame) -> DataFrame:
    before = df.count()
    df = df.dropDuplicates(["customer_id", "timestamp", "Amount"])
    after = df.count()
    logger.info(f"Deduplication: {before - after:,} rows removed")
    return df


def handle_nulls(df: DataFrame) -> DataFrame:
    # Drop rows where core fields are null
    critical_cols = ["Time", "Amount", "Class", "customer_id"]
    df = df.dropna(subset=critical_cols)

    # Fill optional string fields with 'unknown'
    string_cols = ["merchant_category", "home_city", "transaction_city", "card_type"]
    for col in string_cols:
        if col in df.columns:
            df = df.fillna("unknown", subset=[col])

    df = df.fillna(1, subset=["card_present"])
    return df


def cast_types(df: DataFrame) -> DataFrame:
    df = df.withColumn("Amount", F.col("Amount").cast("double"))
    df = df.withColumn("Time", F.col("Time").cast("double"))
    df = df.withColumn("Class", F.col("Class").cast("integer"))
    df = df.withColumn("card_present", F.col("card_present").cast("integer"))

    if "timestamp" in df.columns:
        df = df.withColumn("timestamp", F.col("timestamp").cast(TimestampType()))

    return df


def remove_anomalies(df: DataFrame) -> DataFrame:
    """Remove rows with physically impossible values."""
    df = df.filter(F.col("Amount") >= 0)
    df = df.filter(F.col("Amount") <= 50000)
    df = df.filter(F.col("Class").isin(0, 1))
    df = df.filter(F.col("Time") >= 0)
    return df


def add_row_id(df: DataFrame) -> DataFrame:
    from pyspark.sql.functions import monotonically_increasing_id
    return df.withColumn("transaction_id", monotonically_increasing_id())


def clean(df: DataFrame) -> DataFrame:
    logger.info("Starting data cleaning pipeline")
    df = cast_types(df)
    df = drop_duplicates(df)
    df = handle_nulls(df)
    df = remove_anomalies(df)
    df = add_row_id(df)
    logger.info(f"Clean dataset: {df.count():,} rows")
    return df
