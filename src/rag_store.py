from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd

try:
    import faiss  # type: ignore
except Exception as e:  # pragma: no cover
    raise ImportError("faiss-cpu is required. Install via requirements.txt") from e

from sentence_transformers import SentenceTransformer


@dataclass
class RAGIndex:
    model_name: str
    embedder: SentenceTransformer
    index: Any
    texts: List[str]
    metas: List[Dict[str, Any]]


def _row_to_text(row: pd.Series) -> str:
    # Keep concise but informative
    return (
        f"Date: {row['date'].date().isoformat()} | "
        f"Merchant: {row['description_norm']} | "
        f"Category: {row['category']} | "
        f"Amount: {row['amount']:.2f}"
    )


def build_rag_index(df: pd.DataFrame, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> RAGIndex:
    """Build an in-memory FAISS index over transactions."""
    embedder = SentenceTransformer(model_name)
    texts = [_row_to_text(r) for _, r in df.iterrows()]
    metas = [{
        "date": r["date"].date().isoformat(),
        "month": r["month"],
        "merchant": r["description_norm"],
        "category": r["category"],
        "amount": float(r["amount"]),
    } for _, r in df.iterrows()]

    emb = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)
    emb = emb.astype("float32")
    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine sim because normalized -> dot product
    index.add(emb)
    return RAGIndex(model_name=model_name, embedder=embedder, index=index, texts=texts, metas=metas)


def query_rag(rag: RAGIndex, query: str, k: int = 8) -> List[Tuple[str, Dict[str, Any], float]]:
    """Return top-k (text, meta, score) for the query."""
    q = rag.embedder.encode([query], convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True).astype("float32")
    scores, idxs = rag.index.search(q, k)
    results = []
    for i, s in zip(idxs[0].tolist(), scores[0].tolist()):
        if i == -1:
            continue
        results.append((rag.texts[i], rag.metas[i], float(s)))
    return results


def summarize_df_for_prompt(df: pd.DataFrame, max_rows: int = 200) -> str:
    """Small summary (safe + token-friendly)."""
    # Keep last N rows only for raw samples
    d = df.sort_values("date").tail(max_rows).copy()
    # Basic totals
    total_income = float(d.loc[d["amount"] > 0, "amount"].sum())
    total_exp = float(d.loc[d["amount"] < 0, "amount"].sum())
    by_cat = (df[df["amount"] < 0]
              .groupby("category")["amount"]
              .sum()
              .sort_values())
    top_cats = by_cat.head(8)  # most negative
    lines = [
        f"Sample window: last {len(d)} transactions",
        f"Income (sample window): {total_income:.2f}",
        f"Expenses (sample window): {total_exp:.2f}",
        "Top spending categories (overall):"
    ]
    for cat, amt in top_cats.items():
        lines.append(f"- {cat}: {amt:.2f}")
    return "\n".join(lines)
