"""Tools the agents can call. All are read-only.

query_data          -> your existing copilot (RAG + Gemini SQL + guardrails + DuckDB)
lookup_definitions  -> RAG over metrics.yaml
lookup_playbook     -> RAG over the analysis playbook
"""
from langchain_core.tools import tool
import copilot.core as core
from agent import rag


@tool
def query_data(question: str) -> str:
    """Answer ONE specific business question from the e-commerce data and return the SQL and result table.
    Ask for the volumes behind any rate, e.g. 'late delivery rate and number of orders by customer state'.
    Data: delivered orders Sep 2016 to Aug 2018, items with categories and prices, states, reviews,
    a 30-day revenue forecast, and late-risk scores for open orders."""
    print(f"   -> query_data: {question}", flush=True)          # live progress in the terminal
    try:
        sql, df = core.answer(question)
    except RuntimeError as e:
        print(f"      failed: {e.args[0]}", flush=True)
        return f"Query failed: {e.args[0]}"
    print(f"      {len(df)} rows", flush=True)
    table = df.head(25).to_string(index=False)
    more = f"\n({len(df)} rows, first 25 shown)" if len(df) > 25 else ""
    return f"SQL:\n{sql}\n\nRESULT:\n{table}{more}"


@tool
def lookup_definitions(topic: str) -> str:
    """Look up the official business definition of a metric or table (revenue, late rate, open orders, dates...)."""
    return "\n\n".join(rag.search(rag.definitions_store, topic, k=3))


@tool
def lookup_playbook(topic: str) -> str:
    """Look up analysis rules that say when a number can be trusted (small bases, partial periods, incomplete data...)."""
    return "\n\n".join(rag.search(rag.playbook_store, topic, k=3))
