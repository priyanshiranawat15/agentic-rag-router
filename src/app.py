"""FastAPI app: SSE chat endpoint, health/config endpoints, static frontend."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import ROOT
from src.context import TurnContext, set_context
from src.graph import graph
from src.llm.router import profiles_summary
from src.rag import retriever
from src.tools import mcp_tavily

log = logging.getLogger("app")
logging.basicConfig(level=logging.INFO)

_ready = asyncio.Event()
_startup: dict[str, Any] = {"chunks": None, "error": None, "tavily_tools": []}


async def _warmup() -> None:
    """Load the embedding model, open Chroma and connect to Tavily MCP ahead of the first request."""
    t = time.perf_counter()
    try:
        _startup["chunks"] = await asyncio.to_thread(retriever.warmup)
    except Exception as exc:  # noqa: BLE001
        _startup["error"] = f"{type(exc).__name__}: {exc}"
        log.exception("RAG warmup failed")
    tools = await mcp_tavily.load_tools()
    _startup["tavily_tools"] = sorted(tools)
    log.info("warmup done in %.1fs (chunks=%s, tavily=%s)", time.perf_counter() - t,
             _startup["chunks"], _startup["tavily_tools"])
    _ready.set()


_warm_task: asyncio.Task | None = None


def ensure_warm() -> asyncio.Task:
    """Start warmup once (at startup, or lazily on the first request if lifespan did not run)."""
    global _warm_task
    if _warm_task is None or _warm_task.get_loop() is not asyncio.get_running_loop():
        _warm_task = asyncio.create_task(_warmup())
    return _warm_task


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Do not accept traffic until embeddings, Chroma and MCP discovery are ready. Cloud
    # Run then pays this cost during instance startup instead of on the first user turn.
    await ensure_warm()
    yield
    if _warm_task:
        _warm_task.cancel()


app = FastAPI(title="Agentic RAG Router", lifespan=lifespan)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list, max_length=20)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _run_graph(ctx: TurnContext, req: ChatRequest) -> None:
    set_context(ctx)
    try:
        if not _ready.is_set():
            await asyncio.wait_for(asyncio.shield(ensure_warm()), timeout=90)
    except asyncio.TimeoutError:
        ctx.trace("agent_error", agent="startup", error="warmup still running; continuing anyway")
    state = {"query": req.query.strip(), "history": req.history[-10:], "step": 0,
             "completed": [], "results": [], "errors": []}
    try:
        async for update in graph.astream(state, stream_mode="updates"):
            for node, delta in update.items():
                ctx.trace(
                    "state_update",
                    node=node,
                    changed={k: (v if k in ("next", "complexity", "step", "completed")
                                 else f"<{len(v)} chars>" if isinstance(v, str)
                                 else f"<{len(v)} items>" if isinstance(v, list) else "…")
                             for k, v in (delta or {}).items()},
                )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        log.exception("graph failed")
        ctx.emit("error", message=f"{type(exc).__name__}: {str(exc)[:300]}")
    finally:
        total = time.perf_counter() - ctx.t0
        ctx.emit(
            "done",
            ttft_ms=None if ctx.first_token_at is None else round((ctx.first_token_at - ctx.t0) * 1000),
            total_ms=round(total * 1000),
            retrieval_ms=round(ctx.rag_ms),
            llm_ms=round(ctx.llm_ms),
            input_tokens=sum(u["input_tokens"] for u in ctx.usage),
            output_tokens=sum(u["output_tokens"] for u in ctx.usage),
            est_cost_usd=round(sum(u["est_cost_usd"] for u in ctx.usage), 6),
            llm_calls=len(ctx.usage),
        )
        ctx.close()


@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    ctx = TurnContext()
    task = asyncio.create_task(_run_graph(ctx, req))

    async def stream():
        try:
            yield _sse("trace", {"kind": "turn_start", "t": 0, "query": req.query[:200]})
            while True:
                try:
                    item = await asyncio.wait_for(ctx.queue.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                if item is None:
                    break
                yield _sse(item["event"], item["data"])
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@app.get("/api/health")
async def health() -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok" if _ready.is_set() and not _startup["error"] else "starting",
            "indexed_chunks": _startup["chunks"],
            "rag_error": _startup["error"],
            "tavily_tools": _startup["tavily_tools"],
            "tavily_error": mcp_tavily.last_error(),
            "providers": sorted({p["provider"] for p in profiles_summary() if p["available"]}),
        }
    )


@app.get("/api/models")
async def models() -> JSONResponse:
    """Routing table (no secrets) for the UI's 'Models' panel."""
    keep = ("key", "provider", "model_id", "capability", "context_tokens", "price_in", "price_out",
            "latency", "available")
    return JSONResponse([{k: p[k] for k in keep} for p in profiles_summary()])


STATIC = ROOT / "static"
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(Path(STATIC) / "index.html", headers={"Cache-Control": "no-cache"})
