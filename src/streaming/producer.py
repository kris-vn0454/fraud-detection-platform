"""
Kafka producer: simulates a live transaction feed at configurable throughput.
Reads from the processed dataset and publishes one transaction per message.
"""

import json
import time
import random
import pandas as pd
import yaml
import logging
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SERIALIZABLE_COLS = [
    "transaction_id", "customer_id", "merchant_id", "merchant_category",
    "Amount", "timestamp", "home_city", "transaction_city",
    "card_type", "card_present", "Class"
]


def create_producer(bootstrap_servers: str) -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8") if k else None,
        acks="all",
        retries=3,
    )


def run_producer(config_path: str = "config/config.yaml",
                 max_messages: int = None) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    stream_cfg = cfg["streaming"]
    topic = stream_cfg["transactions_topic"]
    tps = stream_cfg["transactions_per_second"]
    delay = 1.0 / tps

    logger.info(f"Loading dataset for streaming...")
    try:
        df = pd.read_csv(cfg["paths"]["raw_data"])
    except FileNotFoundError:
        logger.error("Raw data not found. Run: python data/generate_data.py first.")
        return

    available_cols = [c for c in SERIALIZABLE_COLS if c in df.columns]
    df_stream = df[available_cols].copy()

    try:
        producer = create_producer(stream_cfg["kafka_bootstrap_servers"])
    except NoBrokersAvailable:
        logger.error("Kafka broker not available. Start Kafka with docker-compose first.")
        return

    logger.info(f"Streaming to topic '{topic}' at {tps} txn/sec...")
    count = 0

    try:
        for _, row in df_stream.iterrows():
            if max_messages and count >= max_messages:
                break

            message = row.to_dict()
            message["amount"] = message.pop("Amount", 0)
            key = message.get("customer_id", "unknown")

            producer.send(topic, key=key, value=message)
            count += 1

            if count % 100 == 0:
                logger.info(f"  Sent {count:,} transactions...")

            time.sleep(delay)

    except KeyboardInterrupt:
        logger.info("Producer stopped by user.")
    finally:
        producer.flush()
        producer.close()
        logger.info(f"Total messages sent: {count:,}")


if __name__ == "__main__":
    run_producer()
