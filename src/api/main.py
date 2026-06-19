"""
FastAPI application.
Endpoints: /predict, /chat, /model/info, /health
"""

import pickle
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from src.api.schemas import (
    TransactionRequest, FraudPredictionResponse,
    ChatRequest, ChatResponse, ModelInfoResponse, SHAPDriver
)
from src.api.predict import load_model, predict_transaction

_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model on startup
    try:
        _state["model_bundle"] = load_model()
        print(f"Model loaded: {_state['model_bundle']['model_name']} "
              f"[{_state['model_bundle']['strategy']}]")
    except FileNotFoundError as e:
        print(f"WARNING: {e}")
    yield
    _state.clear()


app = FastAPI(
    title="Fraud Detection API",
    description="Production credit card fraud detection with SHAP explainability and RAG analyst assistant.",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    model_loaded = "model_bundle" in _state
    return {"status": "ok", "model_loaded": model_loaded}


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    if "model_bundle" not in _state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    b = _state["model_bundle"]
    return ModelInfoResponse(
        model_name=b["model_name"],
        strategy=b["strategy"],
        threshold=b["threshold"],
        roc_auc=b["metrics"]["roc_auc"],
        f1=b["metrics"]["f1"],
        recall=b["metrics"]["recall"],
        precision=b["metrics"]["precision"],
        feature_count=len(b["feature_cols"]),
    )


@app.post("/predict", response_model=FraudPredictionResponse)
def predict(request: TransactionRequest):
    if "model_bundle" not in _state:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")

    txn = request.model_dump()
    txn["amount"] = txn.pop("amount")

    result = predict_transaction(txn, _state["model_bundle"])

    drivers = [SHAPDriver(**d) for d in result["top_shap_drivers"]]

    return FraudPredictionResponse(
        transaction_id=request.transaction_id,
        fraud_probability=result["fraud_probability"],
        fraud_predicted=result["fraud_predicted"],
        risk_level=result["risk_level"],
        decision_threshold=result["decision_threshold"],
        top_shap_drivers=drivers,
        model_version=f"{_state['model_bundle']['model_name']}_{_state['model_bundle']['strategy']}",
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        from src.genai.chatbot import answer_question
        answer, sources = answer_question(request.question, request.transaction_id)
        return ChatResponse(answer=answer, sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
