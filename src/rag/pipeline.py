"""Explicit retrieve -> augment -> generate pipeline (used by the RAGAS evaluation).

The Research Agent reaches the same retriever through the `rag_search` tool; this module exists so the
five required RAG stages are visible as plain code and so evaluation can run them without the supervisor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.context import get_context
from src.llm.router import approx_tokens, generate, route, text_of
from src.rag import retriever

RAG_SYSTEM_PROMPT = """You answer questions about LLM-agent and RAG research using ONLY the numbered context
chunks provided. Cite the supporting chunk tag(s) like [S1] after every claim. If the context does not contain
the answer, say you cannot find it in the corpus. Be concise (3-6 sentences)."""

RAG_USER_TEMPLATE = "Context chunks:\n\n{context}\n\nQuestion: {question}\n\nAnswer with citations:"


@dataclass
class RagAnswer:
    question: str
    answer: str
    contexts: list[str]
    chunk_ids: list[str]
    model: str
    retrieval_ms: float
    llm_ms: float
    ttft_ms: float | None
    total_ms: float
    cost_usd: float
    hits: list[dict[str, Any]] = field(default_factory=list)


async def answer_with_rag(question: str, k: int | None = None, complexity: str = "medium") -> RagAnswer:
    import asyncio
    import time

    ctx = get_context()
    t0 = time.perf_counter()
    hits = await asyncio.to_thread(retriever.retrieve, question, k)  # 1. retrieval
    context = retriever.format_context(hits)  # 2. augmentation
    msgs = [SystemMessage(content=RAG_SYSTEM_PROMPT),
            HumanMessage(content=RAG_USER_TEMPLATE.format(context=context, question=question))]
    decision = route("rag_pipeline", "research", complexity, approx_tokens(msgs), 400)
    ai, profile = await generate(decision, msgs, stream_tokens=True, temperature=0.1)  # 3. generation
    total = (time.perf_counter() - t0) * 1000
    return RagAnswer(
        question=question,
        answer=text_of(ai),
        contexts=[h["text"] for h in hits],
        chunk_ids=[h["chunk_id"] for h in hits],
        model=profile.label,
        retrieval_ms=ctx.rag_ms,
        llm_ms=ctx.llm_ms,
        ttft_ms=None if ctx.first_token_at is None else (ctx.first_token_at - t0) * 1000,
        total_ms=total,
        cost_usd=sum(u["est_cost_usd"] for u in ctx.usage),
        hits=hits,
    )
