"""Per-request turn context: event queue (-> SSE), citation registry, usage accounting.

A TurnContext lives in a ContextVar so tools and agents can emit trace events and register
citations without threading extra arguments through LangGraph node signatures.
"""
from __future__ import annotations

import asyncio
import re
import time
from contextvars import ContextVar
from typing import Any


class TurnContext:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        try:
            self._loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        self.t0 = time.perf_counter()
        self.first_token_at: float | None = None
        self.rag_ms = 0.0
        self.llm_ms = 0.0
        self.citations: dict[str, dict[str, Any]] = {}
        self._web_urls: dict[str, str] = {}
        self._rag_ids: dict[str, str] = {}
        self.usage: list[dict[str, Any]] = []
        self.llm_decisions: list[dict[str, Any]] = []
        # A provider/tool that has already failed should not consume the rest of the
        # same turn with repeated retries.
        self.failed_providers: set[str] = set()
        self.failed_mcp_tools: set[tuple[str, str]] = set()

    # ---- events -------------------------------------------------------------------
    def emit(self, event: str, **data: Any) -> None:
        self._put({"event": event, "data": data})

    def trace(self, kind: str, **data: Any) -> None:
        self.emit("trace", kind=kind, t=round(time.perf_counter() - self.t0, 3), **data)

    def token(self, text: str) -> None:
        if self.first_token_at is None:
            self.first_token_at = time.perf_counter()
        self.emit("token", text=text)

    def _put(self, item: dict[str, Any] | None) -> None:
        # Tools may run in worker threads (asyncio.to_thread); asyncio.Queue is not thread-safe.
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self.queue.put_nowait, item)
        else:
            self.queue.put_nowait(item)

    def close(self) -> None:
        self._put(None)

    # ---- citations ----------------------------------------------------------------
    def register_rag(self, chunk_id: str, meta: dict[str, Any], text: str, score: float | None) -> str:
        """Return the citation tag (S1, S2, ...) for a retrieved chunk (stable within a turn)."""
        if chunk_id in self._rag_ids:
            return self._rag_ids[chunk_id]
        tag = f"S{len(self._rag_ids) + 1}"
        self._rag_ids[chunk_id] = tag
        arxiv_id = meta.get("arxiv_id", "")
        self.citations[tag] = {
            "tag": tag,
            "type": "rag",
            "chunk_id": chunk_id,
            "source_id": arxiv_id,
            "title": meta.get("title", ""),
            "page": meta.get("page"),
            "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "",
            "snippet": text[:400],
            "score": None if score is None else round(float(score), 4),
        }
        return tag

    def register_web(self, url: str, title: str = "") -> str:
        if url in self._web_urls:
            return self._web_urls[url]
        tag = f"W{len(self._web_urls) + 1}"
        self._web_urls[url] = tag
        self.citations[tag] = {
            "tag": tag,
            "type": "web",
            "source_id": url,
            "title": title or url,
            "url": url,
            "snippet": "",
            "score": None,
        }
        return tag

    def cited_tags(self, text: str) -> list[str]:
        seen: list[str] = []
        for tag in re.findall(r"\[((?:S|W)\d+)\]", text):
            if tag in self.citations and tag not in seen:
                seen.append(tag)
        return seen


_current: ContextVar[TurnContext | None] = ContextVar("turn_context", default=None)


def set_context(ctx: TurnContext | None) -> None:
    _current.set(ctx)


def get_context() -> TurnContext:
    ctx = _current.get()
    if ctx is None:  # used by scripts/tests that call agents outside of a request
        ctx = TurnContext()
        _current.set(ctx)
    return ctx
