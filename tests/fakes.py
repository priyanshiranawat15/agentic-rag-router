"""Deterministic fake chat models so the graph/SSE stack can be tested without API keys."""
from __future__ import annotations

import json

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

FAIL_PROVIDERS: set[str] = set()


class FakeChat:
    def __init__(self, provider: str, model_id: str) -> None:
        self.provider, self.model_id, self.tools = provider, model_id, []

    def bind_tools(self, tools):
        c = FakeChat(self.provider, self.model_id)
        c.tools = list(tools)
        return c

    def _reply(self, messages) -> AIMessage:
        if self.provider in FAIL_PROVIDERS:
            raise RuntimeError(f"{self.provider} simulated outage")
        system = messages[0].content
        usage = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
        if "SUPERVISOR" in system:
            done = "completed: []" not in messages[-1].content
            d = {"next": "FINISH" if done else "research", "complexity": "medium",
                 "instruction": "Explain Self-RAG retrieval decisions", "reason": "needs corpus evidence"}
            return AIMessage(content=json.dumps(d), usage_metadata=usage)
        if "RESEARCH AGENT" in system:
            if not any(isinstance(m, ToolMessage) for m in messages):
                return AIMessage(content="", usage_metadata=usage, tool_calls=[
                    {"name": "rag_search", "args": {"query": "Self-RAG reflection tokens retrieve", "k": 3}, "id": "c1"}])
            return AIMessage(content="Self-RAG emits a Retrieve reflection token [S1].", usage_metadata=usage)
        if "FINAL WRITER" in system:
            return AIMessage(content="Self-RAG decides adaptively via reflection tokens [S1].", usage_metadata=usage)
        raise AssertionError("unexpected prompt")

    async def ainvoke(self, messages):
        return self._reply(messages)

    async def astream(self, messages):
        full = self._reply(messages)
        for i, word in enumerate(full.content.split(" ")):
            yield AIMessageChunk(content=("" if i == 0 else " ") + word,
                                 usage_metadata=full.usage_metadata if i == 0 else None)


def install(monkeypatch) -> None:
    import dataclasses

    from src.llm import router

    monkeypatch.setattr(router, "settings",
                        dataclasses.replace(router.settings, google_api_key="x", nvidia_api_key="y"))
    router._MODEL_CACHE.clear()
    monkeypatch.setattr(router, "build_chat_model",
                        lambda profile, temperature=0.2: FakeChat(profile.provider, profile.model_id))
