"""Orchestrates the full ETL pipeline: ingest → clean → partition → save as parquet."""

import yaml
import logging
import os
from src.etl.ingest import get_spark, load_raw, validate_schema
from src.etl.clean import clean

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_etl(config_path: str = "config/config.yaml") -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    spark = get_spark("FraudDetection-ETL")
    spark.sparkContext.setLogLevel("WARN")

    logger.info("─── Phase 1: Ingest ───────────────────────────────────")
    raw_df = load_raw(spark, cfg["paths"]["raw_data"])
    validate_schema(raw_df)

    logger.info("─── Phase 2: Clean ────────────────────────────────────")
    clean_df = clean(raw_df)

    logger.info("─── Phase 3: Partition & Save ─────────────────────────")
    output_path = cfg["paths"]["processed_data"]
    os.makedirs(output_path, exist_ok=True)

    (
        clean_df
        .repartition(8)
        .write
        .mode("overwrite")
        .partitionBy("Class")           # partition by fraud label for efficient reads
        .parquet(output_path)
    )

    logger.info(f"ETL complete. Parquet written to: {output_path}")

    fraud_count = clean_df.filter("Class = 1").count()
    total = clean_df.count()
    logger.info(f"Total: {total:,} | Fraud: {fraud_count:,} | Rate: {fraud_count/total*100:.3f}%")

    spark.stop()


if __name__ == "__main__":
    run_etl()
