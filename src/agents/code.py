"""Code Agent: analysis / generation grounded in the project's own source (+ Tavily for API docs)."""
from __future__ import annotations

import re
from typing import Any

from src.agents.base import AgentResult, exec_tool, run_tool_agent
from src.tools import mcp_tavily
from src.tools.local_tools import grep_code, list_code_files, read_code_file

NAME = "code"

SYSTEM_PROMPT = """You are the CODE AGENT in a multi-agent system. You analyse, explain, debug and write code.
Tools:
  - list_code_files / read_code_file / grep_code : read-only access to THIS system's own source tree
    (FastAPI app, LangGraph orchestration, RAG pipeline, agents, router, frontend).
  - tavily_search (live web via Tavily MCP) : library/API documentation and recent releases.

Rules:
- If the user pasted code in the request, analyse that code directly; only browse the repo when the question
  is about this system or its files.
- When you reference repo code, quote file paths and line numbers exactly as the tools returned them
  (e.g. src/llm/router.py:120).
- When you write code, make it complete, runnable and minimal; use fenced code blocks with a language tag.
- MANDATORY: when the instruction mentions latest/current documentation, an API, a release, a version, or
  deprecation, call tavily_search before answering and cite web facts as [W1], [W2].
- Be precise about what you verified (tool output) versus what you infer.
Return your findings and any code for the final writer; keep prose tight."""

_CURRENT_DOCS = re.compile(
    r"\b(latest|current|documentation|docs?|api|release|version|deprecated|deprecation)\b", re.I
)


async def get_tools() -> list[Any]:
    return [list_code_files, read_code_file, grep_code, *await mcp_tavily.tools_matching("search")]


async def run(instruction: str, complexity: str, history: list | None = None) -> AgentResult:
    tools = await get_tools()
    # Tool choice by an LLM is probabilistic. For current API/documentation tasks, make
    # the Code agent's use of the shared MCP search capability explicit and inspectable.
    if _CURRENT_DOCS.search(instruction):
        tavily = next((t for t in tools if t.name.lower().replace("-", "_") == "tavily_search"), None)
        if tavily is not None:
            web_context = await exec_tool(
                NAME,
                tavily,
                tavily.name,
                {"query": instruction[:500], "search_depth": "fast", "max_results": 5},
            )
            instruction += "\n\nCurrent documentation retrieved by the Code agent:\n" + web_context
    return await run_tool_agent(NAME, "code", SYSTEM_PROMPT, instruction, tools, complexity, history)
