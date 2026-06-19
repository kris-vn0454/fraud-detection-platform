"""
Fraud analyst chatbot interface.
Wraps the RAG chain and provides a simple CLI for interactive querying.
"""

from typing import Tuple, List


def answer_question(question: str,
                    transaction_id: str = None) -> Tuple[str, List[str]]:
    """Entry point used by FastAPI /chat endpoint."""
    from src.genai.chain import query_rag
    return query_rag(question, transaction_id)


def interactive_cli():
    """Command-line fraud analyst chatbot."""
    print("\n" + "="*60)
    print("  Fraud Analyst Assistant (RAG + Claude)")
    print("  Type 'exit' to quit.")
    print("="*60 + "\n")

    while True:
        try:
            question = input("Analyst: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            break

        txn_id = None
        if "TXN-" in question.upper():
            import re
            match = re.search(r"TXN-\w+", question, re.IGNORECASE)
            if match:
                txn_id = match.group()

        print("\nAssistant: Retrieving context and generating answer...\n")
        try:
            answer, sources = answer_question(question, txn_id)
            print(f"Assistant:\n{answer}")
            if sources:
                print(f"\n[Retrieved {len(sources)} context document(s)]")
        except EnvironmentError as e:
            print(f"Error: {e}")
            print("Set your GROQ_API_KEY environment variable to use the chatbot.")
        print()


if __name__ == "__main__":
    interactive_cli()
