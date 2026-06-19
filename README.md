# Credit Card Fraud Detection Platform

A production-grade, end-to-end fraud detection platform for large-scale banking datasets. Combines classical machine learning, real-time streaming, MLOps, explainable AI, and a GenAI-powered fraud analyst assistant powered by **Groq (llama3-70b-8192)**.

---

## Architecture Overview

```
Raw Data (CSV)
     │
     ▼
┌─────────────┐     ┌──────────────────┐
│  PySpark    │────▶│  Feature Store   │
│  ETL        │     │  (SQLite/Parquet) │
└─────────────┘     └──────────────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │  Feature Engineering  │
                 │  Behavioral · Transact│
                 │  Temporal · Geo       │
                 └──────────────────────┘
                            │
                            ▼
            ┌───────────────────────────────┐
            │        Model Training          │
            │  Logistic · RF · XGB · GBM    │
            │  SMOTE · Undersample ·         │
            │  Weighted · Threshold          │
            │  (MLflow experiment tracking)  │
            └───────────────────────────────┘
                     │              │
                     ▼              ▼
             ┌────────────┐  ┌──────────────┐
             │  SHAP XAI  │  │   Evidently   │
             │  Explain.  │  │   Monitoring  │
             └────────────┘  └──────────────┘
                     │
                     ▼
          ┌──────────────────────┐
          │   FastAPI /predict   │◀──── Kafka Streaming
          │   FastAPI /chat      │      (real-time scoring)
          └──────────────────────┘
                     │
                     ▼
          ┌──────────────────────┐
          │  LangChain RAG       │
          │  ChromaDB + Groq     │
          │  Fraud Analyst Chat  │
          └──────────────────────┘
                     │
                     ▼
          ┌──────────────────────┐
          │  Streamlit Dashboard  │
          └──────────────────────┘
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Environment | Conda |
| Batch Processing | PySpark 3.4 (requires Java 17) |
| Real-time Streaming | Apache Kafka |
| ML Models | Scikit-learn 1.3, XGBoost 1.7, LightGBM 3.3 |
| Imbalance Handling | imbalanced-learn 0.11 (SMOTE, undersampling) |
| Explainability | SHAP 0.42 |
| Experiment Tracking | MLflow 2.8 |
| Model Monitoring | Evidently AI 0.5 |
| GenAI / RAG | LangChain 0.3, ChromaDB 0.4, Groq API (llama3-70b-8192) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Model Serving | FastAPI 0.104, Uvicorn |
| Dashboard | Streamlit 1.28 |
| Containerization | Docker, Docker Compose |

---

## Dataset

This project uses the [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset as a reference (284,807 transactions).

The platform includes a **required** synthetic data generator (`data/generate_data.py`) that produces a 39-column enriched dataset — the feature engineering pipeline requires customer_id, merchant_category, home_city, transaction_city, card_type, and card_present columns that the raw Kaggle CSV does not include.

> **You must run `python data/generate_data.py` before running the ETL pipeline.**

---

## Quick Start

### 1. Prerequisites — Java 17

PySpark requires Java. Install it with Homebrew:

```bash
brew install openjdk@17
echo 'export JAVA_HOME=$(/usr/libexec/java_home -v 17 2>/dev/null || echo "/opt/homebrew/opt/openjdk@17")' >> ~/.zshrc
echo 'export PATH="$JAVA_HOME/bin:$PATH"' >> ~/.zshrc
source ~/.zshrc
java -version
# Expected: openjdk version "17.x.x"
```

### 2. Create Conda Environment

```bash
conda create -n fraud-detection python=3.11 -y
conda activate fraud-detection
```

### 3. Install Core Packages via Conda

```bash
conda install -c conda-forge \
  pandas=2.1.0 numpy=1.24.3 scipy=1.11.3 \
  pyarrow=13.0.0 scikit-learn=1.3.0 \
  xgboost=1.7.6 lightgbm=3.3.5 joblib=1.3.2 \
  matplotlib=3.8.0 seaborn=0.13.0 \
  pyyaml=6.0.1 click=8.1.7 tqdm=4.66.1 \
  sqlalchemy=2.0.23 -y
```

### 4. Install Remaining Packages via pip

```bash
pip install -r requirements.txt
pip install "setuptools<70"
pip install sentence_transformers
```

> **Why `setuptools<70`?** MLflow uses `pkg_resources` which is bundled in setuptools. Versions 70+ no longer export `pkg_resources` in a way that MLflow expects — downgrading resolves this.
>
> **Why `sentence_transformers`?** ChromaDB uses it for local embeddings. It is not auto-installed by the chromadb package.

### 5. Configure Environment Variables

```bash
cp .env.example .env
# Edit .env and set your Groq API key:
# GROQ_API_KEY=gsk_your_key_here
```

Get your free Groq API key at [console.groq.com](https://console.groq.com).

---

## Running the Platform

### Step 1 — Generate the Dataset

```bash
python data/generate_data.py
```

Expected output:
```
Dataset generated: 284,807 rows | Fraud: 4,898 (1.72%)
Saved to: data/raw/creditcard.csv
```

### Step 2 — Run the ETL Pipeline

```bash
python -m src.etl.pipeline
```

Loads raw CSV → cleans → deduplicates → partitions by fraud label → saves as Snappy-compressed Parquet to `data/processed/`.

### Step 3 — Run Feature Engineering

```bash
python -m src.features.pipeline
```

Engineers 34 features across 4 categories (behavioral, transactional, temporal, geolocation) and persists to a SQLite feature store at `data/feature_store/features.db`.

### Step 4 — Train Models

```bash
python -m src.models.train
```

Trains 4 models × 4 imbalance strategies = **16 MLflow experiment runs**. Saves best model to `models/best_model.pkl`.

### Step 5 — View MLflow Experiments

```bash
mlflow ui --port 5000
# Open: http://localhost:5000
# Note: If port 5000 is in use on macOS (AirPlay), use --port 5001
```

### Step 6 — Ingest Knowledge Base for RAG

```bash
python -m src.genai.ingest
```

Indexes fraud cases and curated fraud pattern summaries into ChromaDB at `data/chroma_db/`.

Expected output:
```
Ingesting 4,898 fraud cases into ChromaDB...
Indexed 4,898 fraud cases.
Ingested fraud pattern summaries.
Total documents in collection: 4903
```

### Step 7 — Start the FastAPI Server

```bash
uvicorn src.api.main:app --reload --port 8000
# API Docs: http://localhost:8000/docs
```

### Step 8 — Launch the Streamlit Dashboard

```bash
streamlit run dashboard/app.py
# Open: http://localhost:8501
```

---

## Services Summary

| Service | URL | Description |
|---|---|---|
| Streamlit Dashboard | http://localhost:8501 | 5-section interactive UI |
| FastAPI (Swagger) | http://localhost:8000/docs | REST API with live testing |
| MLflow UI | http://localhost:5000 | Experiment tracking |

---

## Streaming (Real-time Scoring)

Requires Docker (starts Kafka):

```bash
# Terminal 1 — start Kafka infrastructure
cd docker && docker-compose up zookeeper kafka -d

# Terminal 2 — start consumer (scores transactions in real time)
python -m src.streaming.consumer

# Terminal 3 — start producer (simulates live transaction feed)
python -m src.streaming.producer
```

---

## Run Full Platform via Docker Compose

```bash
cp .env.example .env    # add GROQ_API_KEY
cd docker
docker-compose up --build

# Services:
#   API          → http://localhost:8000
#   Dashboard    → http://localhost:8501
#   MLflow       → http://localhost:5000
#   ChromaDB     → http://localhost:8001
```

---

## Run Monitoring Reports

```bash
python -m src.monitoring.drift
# HTML reports saved to reports/monitoring/
```

---

## Use the Fraud Analyst Chatbot (CLI)

```bash
python -m src.genai.chatbot

# Example questions:
# "What are the top fraud patterns?"
# "Why are wire transfer transactions high risk?"
# "Explain the SHAP drivers for online gambling fraud."
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | API health check |
| GET | `/model/info` | Current model metadata |
| POST | `/predict` | Score a transaction |
| POST | `/chat` | Ask the RAG fraud analyst |

**Example predict request:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST_4421",
    "merchant_id": "MERCH_301",
    "merchant_category": "online_gambling",
    "amount": 1500.00,
    "timestamp": "2023-06-15T02:34:00",
    "home_city": "New York",
    "transaction_city": "Los Angeles",
    "card_type": "visa",
    "card_present": 0
  }'
```

---

## Feature Engineering (34 Features)

| Category | Features |
|---|---|
| **Behavioral** | txn_count_1h/6h/24h/168h, spend_sum_1h/24h, cust_avg_amount, amount_z_score, time_since_last_txn |
| **Transactional** | merchant_risk_score, amount_bin, amount_log, card_not_present, is_high_value, is_round_amount |
| **Temporal** | hour, day_of_week, is_weekend, is_unusual_hour, hour_sin/cos, dow_sin/cos |
| **Geolocation** | is_cross_city, dist_from_home_km, is_high_distance, location_risk_score |

---

## Model Training (16 Runs)

| Model | Strategies |
|---|---|
| Logistic Regression | SMOTE, Undersampling, Weighted Loss, Threshold Tuning |
| Random Forest | SMOTE, Undersampling, Weighted Loss, Threshold Tuning |
| XGBoost | SMOTE, Undersampling, Weighted Loss, Threshold Tuning |
| Gradient Boosting | SMOTE, Undersampling, Weighted Loss, Threshold Tuning |

---

## Project Structure

```
fraud-detection-platform/
├── data/
│   ├── raw/                    # Raw CSV (synthetic or Kaggle)
│   ├── processed/              # PySpark parquet output
│   ├── feature_store/          # SQLite feature store
│   ├── chroma_db/              # ChromaDB vector store
│   └── generate_data.py        # Synthetic data generator (39-column)
├── src/
│   ├── etl/                    # PySpark ETL pipeline
│   │   ├── ingest.py
│   │   ├── clean.py
│   │   └── pipeline.py
│   ├── features/               # Feature engineering (34 features)
│   │   ├── behavioral.py
│   │   ├── transactional.py
│   │   ├── temporal.py
│   │   ├── geolocation.py
│   │   └── pipeline.py
│   ├── models/                 # Model training + imbalance handling
│   │   ├── imbalance.py
│   │   └── train.py
│   ├── evaluation/             # Metrics, threshold tuning, SHAP
│   │   ├── metrics.py
│   │   ├── threshold.py
│   │   └── explainability.py
│   ├── monitoring/             # Evidently drift + performance tracking
│   │   ├── drift.py
│   │   └── performance.py
│   ├── api/                    # FastAPI serving layer
│   │   ├── main.py
│   │   ├── predict.py
│   │   └── schemas.py
│   ├── genai/                  # LangChain RAG + Groq chatbot
│   │   ├── ingest.py
│   │   ├── chain.py
│   │   └── chatbot.py
│   └── streaming/              # Kafka producer + consumer
│       ├── producer.py
│       └── consumer.py
├── dashboard/
│   └── app.py                  # Streamlit dashboard (5 sections)
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── config/
│   └── config.yaml
├── models/                     # Saved model artifacts
│   └── best_model.pkl
├── mlruns/                     # MLflow experiment artifacts
├── reports/                    # Evaluation + monitoring reports
├── .env.example                # Environment variable template
├── requirements.txt
└── README.md
```

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `No module named 'pyspark'` | Conda env not active: `conda activate fraud-detection` |
| `Java gateway process exited` | Java not found. Run: `brew install openjdk@17` then `source ~/.zshrc` |
| `No module named 'pkg_resources'` | Run: `pip install "setuptools<70"` |
| `Missing required columns: customer_id, merchant_category` | Run `python data/generate_data.py` before the ETL pipeline |
| `No module named 'sentence_transformers'` | Run: `pip install sentence_transformers` |
| `GROQ_API_KEY not set` | Add `GROQ_API_KEY=gsk_...` to your `.env` file |
| Port 5000 in use (macOS AirPlay) | Use `mlflow ui --port 5001` |
| `ResolutionImpossible` during pip install | Use exact pinned versions from requirements.txt (langchain 0.3.x ecosystem) |

---

## Key Features

| Feature | Implementation |
|---|---|
| Class imbalance | SMOTE, undersampling, class weights, threshold tuning |
| 4 ML models | Logistic Regression, Random Forest, XGBoost, Gradient Boosting |
| Experiment tracking | MLflow: 16 runs (4 models × 4 strategies) |
| Explainability | SHAP summary, waterfall, force plots |
| Real-time scoring | Kafka + on-the-fly feature engineering |
| Drift detection | Evidently AI HTML reports |
| GenAI assistant | LangChain 0.3 RAG + ChromaDB + Groq llama3-70b-8192 |
| REST API | FastAPI with Pydantic validation |
| Dashboard | 5-section Streamlit app |

---

## Author

**Venkata Rama Krishna Nallabelli**
- Email: venkataramakrishnanallabelli@gmail.com
- GitHub: [github.com/rama0832/Projects](https://github.com/rama0832/Projects)
- LinkedIn: [linkedin.com/in/venkata-rama-krishna-nallabelli](https://linkedin.com/in/venkata-rama-krishna-nallabelli)
