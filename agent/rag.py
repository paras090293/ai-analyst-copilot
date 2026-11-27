"""RAG for the agents, built with LangChain.

Two knowledge sources, two retrievers:
  1. metrics.yaml          -> business definitions (what a metric means)
  2. analysis_playbook.md  -> analysis rules (how to judge a number: small bases, partial periods...)
Both are embedded with the same MiniLM model the copilot already loaded, and stored in an in-memory vector store.
"""
import os, re
import yaml
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
import copilot.core as core

HERE = os.path.dirname(os.path.abspath(__file__))


class MiniLMEmbeddings(Embeddings):
    """Wraps the copilot's sentence-transformers model in LangChain's Embeddings interface (no second download)."""
    def embed_documents(self, texts):
        return core._emb.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text):
        return core._emb.encode([text], normalize_embeddings=True)[0].tolist()


emb = MiniLMEmbeddings()

# 1. Business definitions: one document per metric
metric_docs = [Document(page_content=d, metadata={"source": "metrics.yaml"}) for d in core.docs]
definitions_store = InMemoryVectorStore.from_documents(metric_docs, emb)

# 2. Analysis playbook: one document per "## " section (chunking by heading)
text = open(os.path.join(HERE, "knowledge", "analysis_playbook.md"), encoding="utf-8").read()
sections = [s.strip() for s in re.split(r"\n(?=## )", text) if s.strip().startswith("## ")]
playbook_docs = [Document(page_content=s, metadata={"source": "analysis_playbook.md",
                                                     "title": s.splitlines()[0][3:]}) for s in sections]
playbook_store = InMemoryVectorStore.from_documents(playbook_docs, emb)


def search(store, query, k):
    return [d.page_content for d in store.similarity_search(query, k=k)]


# Rules that must always be checked when certain words appear (RAG can miss them by similarity alone)
RULES = {d.metadata["title"]: d.page_content for d in playbook_docs}
TRIGGERS = {
    "Late risk scores are a ranking": ["late_risk", "late risk", "risk score", "high-risk", "high risk"],
    "Small base effect": ["growth", "grew", "increase"],
    "Partial periods": ["year", "2016", "2017", "2018", "yoy"],
    "Incomplete recent data": ["aug 2018", "august 2018", "drop", "decline", "recent"],
    "Forecast range": ["forecast"],
    "Rates need volumes": ["rate", "%"],
}


def rules_for(text, k=4):
    """Similarity search plus any rule whose trigger words appear in the text, without duplicates."""
    found = search(playbook_store, text, k=k)
    low = text.lower()
    for title, words in TRIGGERS.items():
        rule = RULES.get(title)
        if rule and rule not in found and any(w in low for w in words):
            found.append(rule)
    return found
