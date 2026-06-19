"""Pydantic request and response models for the FastAPI serving layer."""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any


class TransactionRequest(BaseModel):
    transaction_id: Optional[str] = Field(None, description="Unique transaction ID")
    customer_id: str
    merchant_id: str
    merchant_category: str
    amount: float = Field(..., gt=0, description="Transaction amount in USD")
    timestamp: str = Field(..., description="ISO-8601 timestamp")
    home_city: str
    transaction_city: str
    card_type: str
    card_present: int = Field(..., ge=0, le=1)

    model_config = {
        "json_schema_extra": {
            "example": {
                "transaction_id": "TXN-8821",
                "customer_id": "CUST_4421",
                "merchant_id": "MERCH_301",
                "merchant_category": "online_shopping",
                "amount": 349.99,
                "timestamp": "2023-06-15T02:34:00",
                "home_city": "New York",
                "transaction_city": "Los Angeles",
                "card_type": "visa",
                "card_present": 0
            }
        }
    }


class SHAPDriver(BaseModel):
    feature: str
    shap_value: float
    feature_value: float
    direction: str


class FraudPredictionResponse(BaseModel):
    transaction_id: Optional[str]
    fraud_probability: float
    fraud_predicted: bool
    risk_level: str                 # LOW / MEDIUM / HIGH / CRITICAL
    decision_threshold: float
    top_shap_drivers: List[SHAPDriver]
    model_version: str


class ChatRequest(BaseModel):
    question: str
    transaction_id: Optional[str] = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "question": "Why was transaction TXN-8821 flagged as fraud?",
                "transaction_id": "TXN-8821"
            }
        }
    }


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]


class ModelInfoResponse(BaseModel):
    model_name: str
    strategy: str
    threshold: float
    roc_auc: float
    f1: float
    recall: float
    precision: float
    feature_count: int
