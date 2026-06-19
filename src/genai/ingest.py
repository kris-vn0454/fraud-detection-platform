"""
RAG knowledge base ingestion.
Indexes fraud cases, SHAP explanations, and feature summaries into ChromaDB
so the fraud analyst chatbot can retrieve relevant context.
"""

import json
import os
import pandas as pd
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import yaml
import logging

logger = logging.getLogger(__name__)


def get_chroma_client(persist_dir: str) -> chromadb.Client:
    os.makedirs(persist_dir, exist_ok=True)
    return chromadb.PersistentClient(path=persist_dir)


def get_collection(client: chromadb.Client, collection_name: str,
                   embedding_model: str = "all-MiniLM-L6-v2"):
    embed_fn = SentenceTransformerEmbeddingFunction(model_name=embedding_model)
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"}
    )


def build_fraud_case_document(row: pd.Series) -> str:
    """Convert a flagged transaction row into a natural language document."""
    return (
        f"Transaction ID: {row.get('transaction_id', 'N/A')}. "
        f"Customer: {row.get('customer_id', 'N/A')} made a "
        f"${row.get('Amount', 0):.2f} transaction at a "
        f"{row.get('merchant_category', 'unknown')} merchant. "
        f"Transaction city: {row.get('transaction_city', 'unknown')}, "
        f"home city: {row.get('home_city', 'unknown')}. "
        f"Card present: {'yes' if row.get('card_present', 1) else 'no'}. "
        f"Hour: {row.get('hour', 'N/A')}. "
        f"This transaction was {'FRAUD' if row.get('Class', 0) == 1 else 'LEGITIMATE'}."
    )


def build_shap_document(txn_id: str, shap_explanation: dict) -> str:
    """Convert SHAP explanation dict into a natural language document."""
    drivers = shap_explanation.get("top_drivers", [])
    driver_text = "; ".join(
        f"{d['feature']} (value={d['feature_value']:.2f}, "
        f"SHAP={d['shap_value']:+.3f}, {d['direction']})"
        for d in drivers[:5]
    )
    return (
        f"SHAP explanation for transaction {txn_id}: "
        f"Base fraud probability={shap_explanation.get('base_value', 0):.3f}. "
        f"Key risk drivers: {driver_text}."
    )


def ingest_fraud_cases(df: pd.DataFrame, collection,
                        batch_size: int = 500) -> None:
    """Index all fraud cases (Class=1) into ChromaDB."""
    fraud_df = df[df["Class"] == 1].copy()
    logger.info(f"Ingesting {len(fraud_df)} fraud cases into ChromaDB...")

    docs, ids, metas = [], [], []
    for idx, (_, row) in enumerate(fraud_df.iterrows()):
        doc = build_fraud_case_document(row)
        txn_id = str(row.get("transaction_id", f"txn_{idx}"))
        docs.append(doc)
        ids.append(f"fraud_case_{txn_id}")
        metas.append({
            "type": "fraud_case",
            "amount": float(row.get("Amount", 0)),
            "merchant_category": str(row.get("merchant_category", "")),
            "transaction_city": str(row.get("transaction_city", "")),
        })

        if len(docs) >= batch_size:
            collection.add(documents=docs, ids=ids, metadatas=metas)
            docs, ids, metas = [], [], []

    if docs:
        collection.add(documents=docs, ids=ids, metadatas=metas)

    logger.info(f"Indexed {len(fraud_df)} fraud cases.")


def ingest_pattern_summaries(collection) -> None:
    """Add curated fraud pattern descriptions to the knowledge base."""
    patterns = [
        {
            "id": "pattern_001",
            "text": (
                "Online gambling transactions at unusual hours (midnight to 5 AM) "
                "combined with card-not-present flag are strong fraud indicators. "
                "These transactions typically show high SHAP values for merchant_risk_score "
                "and is_unusual_hour features."
            )
        },
        {
            "id": "pattern_002",
            "text": (
                "Cross-city transactions where the customer's home city differs from "
                "the transaction city by more than 500 km, especially when combined with "
                "a high-value amount (>$1000) and no card present, show elevated fraud risk."
            )
        },
        {
            "id": "pattern_003",
            "text": (
                "Rapid transaction velocity — more than 3 transactions within 1 hour — "
                "is a strong behavioral indicator of account takeover or card testing fraud."
            )
        },
        {
            "id": "pattern_004",
            "text": (
                "Wire transfer and cryptocurrency merchant categories have the highest "
                "fraud risk scores (0.40–0.45). Transactions in these categories with "
                "amounts that are large round numbers (e.g., $500, $1000) are frequently "
                "associated with fraud."
            )
        },
        {
            "id": "pattern_005",
            "text": (
                "Amount z-score above 3.0 (transaction amount more than 3 standard "
                "deviations from the customer's own average) is a reliable anomaly signal. "
                "Combined with card-not-present, this pattern has ~65% fraud rate."
            )
        },
    ]

    collection.add(
        documents=[p["text"] for p in patterns],
        ids=[p["id"] for p in patterns],
        metadatas=[{"type": "fraud_pattern"} for _ in patterns]
    )
    logger.info("Ingested fraud pattern summaries.")


def run_ingestion(config_path: str = "config/config.yaml") -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    from src.features.pipeline import load_from_feature_store
    df = load_from_feature_store(cfg["paths"]["feature_store"])

    client = get_chroma_client(cfg["genai"]["chroma_persist_dir"])
    collection = get_collection(client, cfg["genai"]["chroma_collection"],
                                 cfg["genai"]["embedding_model"])

    ingest_fraud_cases(df, collection)
    ingest_pattern_summaries(collection)
    logger.info(f"Total documents in collection: {collection.count()}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_ingestion()
