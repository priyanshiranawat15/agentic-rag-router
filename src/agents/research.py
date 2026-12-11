"""Research Agent: RAG over the paper corpus + live web search (Tavily MCP) -> cited answers."""
from __future__ import annotations

from typing import Any

from src.agents.base import AgentResult, run_tool_agent
from src.tools import mcp_tavily
from src.tools.local_tools import rag_search

NAME = "research"

SYSTEM_PROMPT = """You are the RESEARCH AGENT in a multi-agent system. You answer knowledge questions with
grounded, cited evidence from two sources:
  1. rag_search      - a vector index of 39 research papers on LLM agents, RAG, tool use and reasoning.
  2. tavily_search / tavily_extract (live web, via Tavily MCP) - for anything recent, time-sensitive, or
     outside the paper corpus (news, releases, current versions, pricing, events after the papers).

Method:
- ALWAYS call rag_search first for conceptual/technical questions that the papers could answer.
- Call web search when the question mentions "latest", "current", "today", "news", a recent year, or when
  rag_search returns weak/irrelevant chunks. Do not use web search for facts the corpus clearly answers.
- Cite every factual claim inline using the exact tags returned by the tools: [S1], [S2] for corpus chunks and
  [W1], [W2] for web results. Never invent a tag; never cite a source you did not see in a tool result.
- If evidence is missing or conflicting, say so explicitly instead of guessing.
Return concise research notes (bullets are fine) that the final writer can turn into an answer."""


async def get_tools() -> list[Any]:
    return [rag_search, *await mcp_tavily.tools_matching("search", "extract")]


async def run(instruction: str, complexity: str, history: list | None = None) -> AgentResult:
    tools = await get_tools()
    if not any("tavily" in t.name.lower() for t in tools):
        instruction += (
            "\n\n(NOTE: live web search is currently unavailable: "
            f"{mcp_tavily.last_error()}. Answer from the corpus and state that limitation.)"
        )
    return await run_tool_agent(NAME, "research", SYSTEM_PROMPT, instruction, tools, complexity, history)
