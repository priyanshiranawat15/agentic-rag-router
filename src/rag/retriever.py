"""Retrieval + augmentation for the RAG pipeline."""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Any

from langchain_chroma import Chroma

from src.config import settings
from src.context import get_context
from src.rag.embeddings import get_embeddings

# Augmentation: retrieved chunks are injected as numbered, source-tagged blocks. The tag ([S1],
# [S2], ...) is the same identifier the UI uses to link the citation to the source chunk.
AUGMENTATION_TEMPLATE = (
    "[{tag}] (paper: {title} | arXiv:{arxiv_id} | page {page})\n{text}"
)


@lru_cache(maxsize=1)
def get_store() -> Chroma:
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )


def warmup() -> int:
    """Load embedding model + open the index so the first user request is not the slow one."""
    get_embeddings().embed_query("warmup")
    return get_store()._collection.count()


def retrieve(query: str, k: int | None = None, arxiv_id: str | None = None) -> list[dict[str, Any]]:
    """Top-k similarity search. Optionally restricted to one paper (used by the Summary Agent)."""
    k = k or settings.rag_top_k
    t = time.perf_counter()
    flt = {"arxiv_id": arxiv_id} if arxiv_id else None
    results = get_store().similarity_search_with_relevance_scores(query, k=k, filter=flt)
    ctx = get_context()
    out = []
    for doc, score in results:
        m = doc.metadata
        tag = ctx.register_rag(m["chunk_id"], m, doc.page_content, score)
        out.append({"tag": tag, "text": doc.page_content, "score": score, **m})
    dur = (time.perf_counter() - t) * 1000
    ctx.rag_ms += dur
    ctx.trace(
        "rag_retrieval",
        query=query,
        k=k,
        filter_arxiv_id=arxiv_id,
        latency_ms=round(dur),
        hits=[
            {"tag": r["tag"], "chunk_id": r["chunk_id"], "score": round(float(r["score"]), 3)}
            for r in out
        ],
    )
    return out


def fetch_paper_chunks(arxiv_id: str, limit: int = 12) -> list[dict[str, Any]]:
    """Return the first `limit` chunks of one paper in reading order (for summarization)."""
    t = time.perf_counter()
    data = get_store().get(where={"arxiv_id": arxiv_id}, include=["documents", "metadatas"])
    rows = sorted(
        zip(data["documents"], data["metadatas"]),
        key=lambda r: (r[1]["page"], r[1]["chunk_id"]),
    )
    ctx = get_context()
    out = []
    # Sample evenly across the paper so a summary covers intro, method and results.
    if len(rows) > limit:
        step = len(rows) / limit
        rows = [rows[int(i * step)] for i in range(limit)]
    for text, m in rows:
        tag = ctx.register_rag(m["chunk_id"], m, text, None)
        out.append({"tag": tag, "text": text, **m})
    dur = (time.perf_counter() - t) * 1000
    ctx.rag_ms += dur
    ctx.trace("rag_retrieval", query=f"[fetch paper {arxiv_id}]", k=len(out), latency_ms=round(dur),
              filter_arxiv_id=arxiv_id,
              hits=[{"tag": r["tag"], "chunk_id": r["chunk_id"]} for r in out])
    return out


def format_context(hits: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        AUGMENTATION_TEMPLATE.format(
            tag=h["tag"], title=h["title"], arxiv_id=h["arxiv_id"], page=h["page"], text=h["text"]
        )
        for h in hits
    )
