"""Summary Agent: citation-preserving summarisation of one paper (corpus) or one web page (Tavily extract)."""
from __future__ import annotations

from typing import Any

from src.agents.base import AgentResult, run_tool_agent
from src.tools import mcp_tavily
from src.tools.local_tools import fetch_paper, find_paper_id

NAME = "summary"

SYSTEM_PROMPT = """You are the SUMMARY AGENT in a multi-agent system. You produce faithful summaries and keep
citations attached to every claim.
Tools:
  - find_paper_id : map a paper title/keywords to its arXiv id in the corpus.
  - fetch_paper   : fetch evenly-sampled chunks of ONE corpus paper in reading order (tags [S1], [S2], ...).
  - tavily_extract (Tavily MCP): extract the full text of a URL the user supplied (tags [W1], ...).

Rules:
- Identify the document to summarise (arXiv id, title, or URL) from the request. If it is a corpus paper,
  fetch it; if it is a URL, extract it. If it is ambiguous, summarise the most likely candidate and say which.
- Structure: 1-sentence TL;DR, then 4-7 bullets (problem, method, key results, limitations).
- EVERY bullet must end with the citation tag(s) of the chunk(s) it came from, exactly as returned by the tools.
  Never add facts that are not in the fetched text, and never invent tags.
- You do not search broadly or answer open questions; you only compress what you fetched."""


async def get_tools() -> list[Any]:
    return [find_paper_id, fetch_paper, *await mcp_tavily.tools_matching("extract")]


async def run(instruction: str, complexity: str, history: list | None = None) -> AgentResult:
    tools = await get_tools()
    return await run_tool_agent(NAME, "summary", SYSTEM_PROMPT, instruction, tools, complexity, history)
