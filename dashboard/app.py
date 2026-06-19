"""
Streamlit Dashboard — Fraud Detection Platform
Sections:
  1. Live Transaction Feed with fraud scores
  2. Model Comparison leaderboard
  3. SHAP Explorer
  4. Drift Monitor
  5. Fraud Analyst Chat (RAG)
"""

import os
import pickle
import json
import sqlite3
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import requests

st.set_page_config(
    page_title="Fraud Detection Platform",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

# ─── Sidebar ────────────────────────────────────────────────────────────────
st.sidebar.title("🔍 Fraud Detection")
st.sidebar.markdown("**Production ML + GenAI Platform**")
page = st.sidebar.radio(
    "Navigate",
    ["📊 Model Overview", "⚡ Live Feed", "🔬 SHAP Explorer",
     "📈 Drift Monitor", "💬 Analyst Chat"]
)
st.sidebar.markdown("---")
st.sidebar.caption("Powered by XGBoost · SHAP · Evidently · Claude RAG")


# ─── Helpers ────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_feature_data():
    db = "data/feature_store/features.db"
    if not os.path.exists(db):
        return pd.DataFrame()
    con = sqlite3.connect(db)
    df = pd.read_sql("SELECT * FROM features LIMIT 5000", con)
    con.close()
    return df


@st.cache_data(ttl=600)
def load_model_results():
    path = "models/best_model.pkl"
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def api_health():
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        return r.json()
    except Exception:
        return {"status": "unreachable", "model_loaded": False}


def api_model_info():
    try:
        r = requests.get(f"{API_BASE}/model/info", timeout=3)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


def api_predict(txn: dict):
    try:
        r = requests.post(f"{API_BASE}/predict", json=txn, timeout=10)
        return r.json() if r.status_code == 200 else {"error": r.text}
    except Exception as e:
        return {"error": str(e)}


def api_chat(question: str, txn_id: str = None):
    try:
        payload = {"question": question}
        if txn_id:
            payload["transaction_id"] = txn_id
        r = requests.post(f"{API_BASE}/chat", json=payload, timeout=30)
        return r.json() if r.status_code == 200 else {"answer": r.text, "sources": []}
    except Exception as e:
        return {"answer": f"Error: {e}", "sources": []}


# ─── Page: Model Overview ───────────────────────────────────────────────────
if page == "📊 Model Overview":
    st.title("📊 Model Overview")

    health = api_health()
    col1, col2, col3 = st.columns(3)
    col1.metric("API Status", health.get("status", "unknown").upper())
    col2.metric("Model Loaded", "✅ Yes" if health.get("model_loaded") else "❌ No")

    info = api_model_info()
    if info:
        col3.metric("ROC-AUC", f"{info.get('roc_auc', 0):.4f}")
        st.markdown("### Best Model Details")
        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("Model", info.get("model_name", "N/A").replace("_", " ").title())
        col_b.metric("Strategy", info.get("strategy", "N/A").title())
        col_c.metric("Threshold", f"{info.get('threshold', 0.5):.2f}")
        col_d.metric("Features", info.get("feature_count", 0))

        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("F1 Score", f"{info.get('f1', 0):.4f}")
        m_col2.metric("Recall", f"{info.get('recall', 0):.4f}")
        m_col3.metric("Precision", f"{info.get('precision', 0):.4f}")
    else:
        st.info("Start the API server to see model info: `uvicorn src.api.main:app --reload`")

    # Show report images if available
    st.markdown("### Evaluation Reports")
    img_cols = st.columns(2)
    for i, img in enumerate(["reports/pr_curve.png", "reports/roc_curve.png",
                               "reports/shap_summary.png", "reports/model_comparison.png"]):
        if os.path.exists(img):
            img_cols[i % 2].image(img, use_column_width=True)


# ─── Page: Live Feed ────────────────────────────────────────────────────────
elif page == "⚡ Live Feed":
    st.title("⚡ Live Transaction Feed")
    st.markdown("Score transactions in real-time using the fraud detection API.")

    with st.form("txn_form"):
        col1, col2 = st.columns(2)
        with col1:
            customer_id = st.text_input("Customer ID", "CUST_4421")
            merchant_id = st.text_input("Merchant ID", "MERCH_301")
            merchant_cat = st.selectbox("Merchant Category", [
                "grocery", "fuel", "restaurant", "retail", "online_shopping",
                "travel", "entertainment", "healthcare", "online_gambling",
                "crypto", "wire_transfer", "atm_withdrawal"
            ])
            amount = st.number_input("Amount ($)", min_value=0.01, value=349.99, step=0.01)
        with col2:
            home_city = st.selectbox("Home City", [
                "New York", "Los Angeles", "Chicago", "Houston", "Phoenix"
            ])
            txn_city = st.selectbox("Transaction City", [
                "New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
                "San Diego", "Dallas", "Austin"
            ])
            card_type = st.selectbox("Card Type", ["visa", "mastercard", "amex", "discover"])
            card_present = st.radio("Card Present", [1, 0], format_func=lambda x: "Yes" if x else "No")
            timestamp = st.text_input("Timestamp", "2023-06-15T02:34:00")

        submitted = st.form_submit_button("🔍 Score Transaction")

    if submitted:
        txn = {
            "transaction_id": f"TXN-{np.random.randint(1000, 9999)}",
            "customer_id": customer_id,
            "merchant_id": merchant_id,
            "merchant_category": merchant_cat,
            "amount": amount,
            "timestamp": timestamp,
            "home_city": home_city,
            "transaction_city": txn_city,
            "card_type": card_type,
            "card_present": card_present
        }

        with st.spinner("Scoring..."):
            result = api_predict(txn)

        if "error" in result:
            st.error(f"API Error: {result['error']}")
        else:
            risk = result.get("risk_level", "UNKNOWN")
            color = {"LOW": "green", "MEDIUM": "orange",
                     "HIGH": "red", "CRITICAL": "darkred"}.get(risk, "gray")

            st.markdown(f"### Risk Level: :{color}[**{risk}**]")
            r1, r2, r3 = st.columns(3)
            r1.metric("Fraud Probability", f"{result.get('fraud_probability', 0):.4f}")
            r2.metric("Fraud Predicted", "YES ⚠️" if result.get("fraud_predicted") else "NO ✅")
            r3.metric("Decision Threshold", f"{result.get('decision_threshold', 0.5):.2f}")

            drivers = result.get("top_shap_drivers", [])
            if drivers:
                st.markdown("### Top SHAP Risk Drivers")
                shap_df = pd.DataFrame(drivers)
                fig = px.bar(shap_df, x="shap_value", y="feature",
                             orientation="h", color="shap_value",
                             color_continuous_scale="RdYlGn_r",
                             title="Feature Contributions to Fraud Score")
                st.plotly_chart(fig, use_container_width=True)


# ─── Page: SHAP Explorer ────────────────────────────────────────────────────
elif page == "🔬 SHAP Explorer":
    st.title("🔬 SHAP Explainability Explorer")

    for img_path, title in [
        ("reports/shap_summary.png", "Global Feature Importance (SHAP Summary)"),
        ("reports/shap_waterfall.png", "Local Explanation (Waterfall)"),
        ("reports/threshold_analysis.png", "Threshold Analysis"),
    ]:
        if os.path.exists(img_path):
            st.markdown(f"### {title}")
            st.image(img_path, use_column_width=True)
        else:
            st.info(f"Run evaluation pipeline to generate: {img_path}")


# ─── Page: Drift Monitor ────────────────────────────────────────────────────
elif page == "📈 Drift Monitor":
    st.title("📈 Model & Data Drift Monitor")

    df = load_feature_data()
    if df.empty:
        st.warning("Feature store is empty. Run the feature pipeline first.")
    else:
        split = int(len(df) * 0.8)
        ref = df.iloc[:split]
        cur = df.iloc[split:]

        st.markdown(f"**Reference window:** {len(ref):,} rows  |  "
                    f"**Current window:** {len(cur):,} rows")

        numeric_cols = [c for c in df.select_dtypes(include=np.number).columns
                        if c not in ("Class", "transaction_id")][:6]

        st.markdown("### Feature Distribution Comparison")
        cols = st.columns(3)
        for i, col in enumerate(numeric_cols):
            with cols[i % 3]:
                fig = go.Figure()
                fig.add_trace(go.Histogram(x=ref[col], name="Reference",
                                           opacity=0.6, nbinsx=30))
                fig.add_trace(go.Histogram(x=cur[col], name="Current",
                                           opacity=0.6, nbinsx=30))
                fig.update_layout(barmode="overlay", title=col,
                                  height=300, margin=dict(t=40, b=20))
                st.plotly_chart(fig, use_container_width=True)

    report_dir = "reports/monitoring"
    if os.path.exists(report_dir):
        reports = sorted(
            [f for f in os.listdir(report_dir) if f.endswith(".html")],
            reverse=True
        )
        if reports:
            st.markdown("### Latest Evidently Reports")
            for r in reports[:3]:
                st.markdown(f"- `{r}`")


# ─── Page: Analyst Chat ─────────────────────────────────────────────────────
elif page == "💬 Analyst Chat":
    st.title("💬 Fraud Analyst Assistant")
    st.markdown("Ask questions about flagged transactions, fraud patterns, or model decisions.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    example_questions = [
        "What are the top fraud patterns this week?",
        "Why are wire transfer transactions high risk?",
        "Explain what features drive fraud in online gambling merchants.",
        "What does SHAP value mean for merchant_risk_score?",
    ]

    st.markdown("**Example questions:**")
    for q in example_questions:
        if st.button(q, key=q):
            st.session_state.pending_question = q

    txn_id_input = st.text_input("Transaction ID (optional)", placeholder="TXN-8821")
    user_q = st.text_input("Your question", placeholder="Why was this transaction flagged?",
                            value=st.session_state.pop("pending_question", ""))

    if st.button("Ask") and user_q:
        with st.spinner("Retrieving context and generating answer..."):
            result = api_chat(user_q, txn_id_input or None)
        st.session_state.chat_history.append(
            {"question": user_q, "answer": result.get("answer", ""),
             "sources": result.get("sources", [])}
        )

    for entry in reversed(st.session_state.chat_history):
        st.markdown(f"**You:** {entry['question']}")
        st.markdown(f"**Assistant:** {entry['answer']}")
        if entry["sources"]:
            with st.expander(f"📄 {len(entry['sources'])} context document(s) retrieved"):
                for s in entry["sources"]:
                    st.caption(s[:300] + "..." if len(s) > 300 else s)
        st.markdown("---")
