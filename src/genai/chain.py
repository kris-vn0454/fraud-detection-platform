"""
LangChain RAG pipeline for the Fraud Analyst Assistant.
Retrieves relevant fraud cases and patterns from ChromaDB,
then generates a natural language answer via Claude.
"""

import os
import yaml
from typing import Tuple, List

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from src.genai.ingest import get_chroma_client, get_collection


FRAUD_ANALYST_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert fraud analyst assistant at a financial institution.
You have access to transaction records, fraud case histories, SHAP model explanations,
and known fraud patterns. Answer analyst questions concisely and accurately.

When explaining why a transaction was flagged:
1. Cite the specific features that drove the fraud score (from SHAP context)
2. Reference similar historical fraud patterns if available
3. Provide a clear risk assessment
4. Suggest any follow-up actions if appropriate

Context from knowledge base:
{context}
"""
    ),
    ("human", "{question}")
])


def build_rag_chain(config_path: str = "config/config.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not set in environment.")

    llm = ChatGroq(
        model=cfg["genai"]["model"],
        groq_api_key=api_key,
        max_tokens=cfg["genai"]["max_tokens"],
        temperature=0.1,
    )

    client = get_chroma_client(cfg["genai"]["chroma_persist_dir"])
    collection = get_collection(client, cfg["genai"]["chroma_collection"],
                                 cfg["genai"]["embedding_model"])

    top_k = cfg["genai"]["top_k_retrieval"]

    def retrieve_context(inputs: dict) -> dict:
        query = inputs["question"]
        if inputs.get("transaction_id"):
            query = f"transaction {inputs['transaction_id']} {query}"

        results = collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas"]
        )
        docs = results["documents"][0] if results["documents"] else []
        context = "\n\n---\n\n".join(docs) if docs else "No relevant context found."
        return {"context": context, "question": inputs["question"],
                "sources": docs}

    chain = (
        retrieve_context
        | RunnablePassthrough.assign(
            answer=(
                {"context": lambda x: x["context"],
                 "question": lambda x: x["question"]}
                | FRAUD_ANALYST_PROMPT
                | llm
                | StrOutputParser()
            )
        )
    )

    return chain


def query_rag(question: str, transaction_id: str = None,
              config_path: str = "config/config.yaml") -> Tuple[str, List[str]]:
    chain = build_rag_chain(config_path)
    result = chain.invoke({"question": question, "transaction_id": transaction_id})
    return result["answer"], result["sources"]
