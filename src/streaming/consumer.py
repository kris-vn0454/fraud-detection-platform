"""
Kafka consumer: reads live transactions, runs feature engineering
and model scoring in real-time, publishes fraud alerts to alerts topic.
"""

import json
import pickle
import logging
import yaml
import numpy as np
import pandas as pd
from kafka import KafkaConsumer, KafkaProducer
from kafka.errors import NoBrokersAvailable

from src.features.transactional import build_transactional_features
from src.features.temporal import build_temporal_features
from src.features.geolocation import build_geolocation_features
from src.api.predict import load_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _message_to_df(msg: dict) -> pd.DataFrame:
    """Convert a raw Kafka message to a one-row DataFrame for feature engineering."""
    row = {
        "Time": 0.0,
        "Amount": msg.get("amount", msg.get("Amount", 0)),
        "customer_id": msg.get("customer_id", "unknown"),
        "merchant_id": msg.get("merchant_id", "unknown"),
        "merchant_category": msg.get("merchant_category", "unknown"),
        "home_city": msg.get("home_city", "unknown"),
        "transaction_city": msg.get("transaction_city", "unknown"),
        "card_type": msg.get("card_type", "visa"),
        "card_present": int(msg.get("card_present", 1)),
        "timestamp": msg.get("timestamp", "2023-01-01T00:00:00"),
        "cust_avg_amount": msg.get("amount", 100),
        "cust_std_amount": 50.0,
        "txn_count_1h": 1, "txn_count_6h": 2,
        "txn_count_24h": 5, "txn_count_168h": 20,
        "spend_sum_1h": msg.get("amount", 0),
        "spend_sum_24h": msg.get("amount", 0) * 3,
        "time_since_last_txn": 3600.0,
        "Class": 0,
        **{f"V{i}": 0.0 for i in range(1, 29)},
    }
    return pd.DataFrame([row])


def run_consumer(config_path: str = "config/config.yaml") -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    stream_cfg = cfg["streaming"]
    servers = stream_cfg["kafka_bootstrap_servers"]

    try:
        model_bundle = load_model()
        logger.info(f"Model loaded: {model_bundle['model_name']}")
    except FileNotFoundError:
        logger.error("Model not found. Run training pipeline first.")
        return

    try:
        consumer = KafkaConsumer(
            stream_cfg["transactions_topic"],
            bootstrap_servers=servers,
            group_id=stream_cfg["consumer_group"],
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
            auto_offset_reset="latest",
            enable_auto_commit=True,
        )
        producer = KafkaProducer(
            bootstrap_servers=servers,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        )
    except NoBrokersAvailable:
        logger.error("Kafka not available. Start with docker-compose up kafka.")
        return

    model = model_bundle["model"]
    threshold = model_bundle["threshold"]
    feature_cols = model_bundle["feature_cols"]
    scaler = model_bundle.get("scaler")

    logger.info(f"Consuming from '{stream_cfg['transactions_topic']}'...")
    processed = flagged = 0

    try:
        for message in consumer:
            txn = message.value
            try:
                df = _message_to_df(txn)
                df = build_transactional_features(df)
                df = build_temporal_features(df)
                df = build_geolocation_features(df)

                available = [c for c in feature_cols if c in df.columns]
                X = df[available].fillna(0).values

                if scaler is not None:
                    X = scaler.transform(X)

                prob = float(model.predict_proba(X)[0, 1])
                is_fraud = prob >= threshold
                processed += 1

                if is_fraud:
                    flagged += 1
                    alert = {
                        "customer_id": txn.get("customer_id"),
                        "amount": txn.get("amount", txn.get("Amount")),
                        "merchant_category": txn.get("merchant_category"),
                        "fraud_probability": round(prob, 4),
                        "threshold": threshold,
                        "timestamp": txn.get("timestamp"),
                    }
                    producer.send(stream_cfg["alerts_topic"], value=alert)
                    logger.warning(
                        f"FRAUD ALERT | customer={txn.get('customer_id')} | "
                        f"amount=${txn.get('amount', 0):.2f} | prob={prob:.3f}"
                    )

                if processed % 500 == 0:
                    logger.info(
                        f"Processed: {processed:,} | Flagged: {flagged:,} "
                        f"({flagged/processed*100:.2f}%)"
                    )

            except Exception as e:
                logger.error(f"Error processing message: {e}")

    except KeyboardInterrupt:
        logger.info("Consumer stopped.")
    finally:
        consumer.close()
        producer.close()


if __name__ == "__main__":
    run_consumer()
