"""Load raw credit card transaction data from CSV into a Spark DataFrame."""

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, DoubleType, StringType, IntegerType, TimestampType
)
import yaml
import logging

logger = logging.getLogger(__name__)


def get_spark(app_name: str = "FraudDetection-ETL") -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )


def _build_schema() -> StructType:
    pca_fields = [StructField(f"V{i}", DoubleType(), True) for i in range(1, 29)]
    base_fields = [
        StructField("Time", DoubleType(), True),
        StructField("Amount", DoubleType(), True),
        StructField("customer_id", StringType(), True),
        StructField("merchant_id", StringType(), True),
        StructField("merchant_category", StringType(), True),
        StructField("home_city", StringType(), True),
        StructField("transaction_city", StringType(), True),
        StructField("card_type", StringType(), True),
        StructField("card_present", IntegerType(), True),
        StructField("timestamp", TimestampType(), True),
        StructField("Class", IntegerType(), True),
    ]
    return StructType(base_fields + pca_fields)


def load_raw(spark: SparkSession, path: str) -> DataFrame:
    logger.info(f"Loading raw data from {path}")
    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv(path)
    )
    logger.info(f"Loaded {df.count():,} rows, {len(df.columns)} columns")
    return df


def validate_schema(df: DataFrame) -> bool:
    required = {"Time", "Amount", "Class", "customer_id", "merchant_category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return True


if __name__ == "__main__":
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)
    spark = get_spark()
    df = load_raw(spark, cfg["paths"]["raw_data"])
    validate_schema(df)
    df.printSchema()
    df.show(5)
    spark.stop()
