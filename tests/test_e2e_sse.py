"""End-to-end: HTTP -> FastAPI -> LangGraph -> tools (real Chroma index) -> SSE, with fake LLMs."""
import asyncio
import json

import httpx

from tests import fakes


def parse_sse(text: str):
    events = []
    for frame in text.split("\n\n"):
        ev, data = None, None
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:])
        if ev:
            events.append((ev, data))
    return events


async def chat(query="How does Self-RAG decide when to retrieve?"):
    from src.app import app
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=120) as c:
        r = await c.post("/api/chat", json={"query": query})
        return parse_sse(r.text)


def test_full_turn(monkeypatch):
    fakes.install(monkeypatch)
    fakes.FAIL_PROVIDERS.clear()
    ev = asyncio.run(chat())
    kinds = [d["kind"] for e, d in ev if e == "trace"]
    assert "agent_route" in kinds and "llm_route" in kinds and "rag_retrieval" in kinds
    assert "".join(d["text"] for e, d in ev if e == "token").startswith("Self-RAG decides")
    cites = [d for e, d in ev if e == "citation"]
    assert cites and cites[0]["tag"] == "S1" and cites[0]["url"].startswith("https://arxiv.org/abs/")
    done = [d for e, d in ev if e == "done"][0]
    assert done["ttft_ms"] is not None and done["llm_calls"] >= 4
    providers = {d["provider"] for e, d in ev if e == "trace" and d["kind"] == "llm_route" and d.get("provider")}
    assert providers == {"gemini", "nvidia"}, providers


def test_provider_failure_falls_back(monkeypatch):
    fakes.install(monkeypatch)
    fakes.FAIL_PROVIDERS.clear()
    fakes.FAIL_PROVIDERS.add("nvidia")
    ev = asyncio.run(chat())
    routes = [d for e, d in ev if e == "trace" and d["kind"] == "llm_route"]
    assert any(r["dimension"] == "fallback" for r in routes)
    assert any(e == "token" for e, _ in ev) and not any(e == "error" for e, _ in ev)


def test_worker_failure_does_not_crash_graph(monkeypatch):
    fakes.install(monkeypatch)
    fakes.FAIL_PROVIDERS.clear()
    from src.agents import research

    async def boom(*a, **k):
        raise RuntimeError("research exploded")

    monkeypatch.setattr(research, "run", boom)
    ev = asyncio.run(chat())
    errs = [d for e, d in ev if e == "trace" and d["kind"] == "agent_error"]
    assert errs and errs[0]["agent"] == "research"
    assert any(e == "done" for e, _ in ev)
    assert any(e == "token" for e, _ in ev)  # finalizer still answers


def test_all_providers_down_still_terminates(monkeypatch):
    fakes.install(monkeypatch)
    fakes.FAIL_PROVIDERS.update({"gemini", "nvidia"})
    ev = asyncio.run(chat())
    assert any(e == "done" for e, _ in ev)
    fakes.FAIL_PROVIDERS.clear()
