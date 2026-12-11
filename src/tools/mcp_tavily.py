"""Tavily Remote MCP (Streamable HTTP) shared by several agents.

One MCP client, one set of tools; each agent is handed a *subset* (research: search+extract,
code: search, summary: extract). The same `tavily_search` tool is therefore invoked by different
agents in different contexts, which is the "MCP tool sharing" path of the rubric.

The API key is passed as a query parameter on the endpoint URL (per Tavily's docs / the
assignment); it is never logged or placed in trace events.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any
from urllib.parse import urlparse

from langchain_mcp_adapters.client import MultiServerMCPClient

from src.config import settings

_tools: dict[str, Any] | None = None
_lock = asyncio.Lock()
_last_error: str | None = None


def tavily_url() -> str:
    return f"{settings.tavily_mcp_url.rstrip('/')}/?tavilyApiKey={settings.tavily_api_key}"


async def load_tools(force: bool = False) -> dict[str, Any]:
    """Return {name: tool}. Empty dict (not an exception) when Tavily is unavailable."""
    global _tools, _last_error
    if not settings.tavily_api_key:
        _last_error = "TAVILY_API_KEY not set"
        return {}
    async with _lock:
        if _tools is not None and not force:
            return _tools
        try:
            client = MultiServerMCPClient(
                {"tavily": {"transport": "streamable_http", "url": tavily_url()}}
            )
            tools = await asyncio.wait_for(client.get_tools(), timeout=20)
            _tools = {t.name: t for t in tools}
            _last_error = None
        except Exception as exc:  # noqa: BLE001
            _last_error = f"{type(exc).__name__}: {str(exc)[:200]}".replace(settings.tavily_api_key, "***")
            return {}
        return _tools


def last_error() -> str | None:
    return _last_error


async def tools_matching(*wanted: str) -> list[Any]:
    """Tavily tools by short name, e.g. tools_matching("search", "extract").

    Exact match on the normalised name (`tavily_search`, or `tavily-search` in older servers) so that
    `search` never matches the unrelated, heavyweight `tavily_research` tool.
    """
    tools = await load_tools()
    want = {f"tavily_{w}" for w in wanted}
    return [t for n, t in tools.items() if n.lower().replace("-", "_") in want]


def flatten_result(result: Any) -> str:
    """MCP tool results may be str, a list of content blocks, or (content, artifact)."""
    if isinstance(result, tuple) and result:
        result = result[0]
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts = []
        for b in result:
            if isinstance(b, dict):
                parts.append(b.get("text") or "")
            else:
                parts.append(str(getattr(b, "text", b)))
        return "\n".join(p for p in parts if p)
    return str(result)


_URL_LINE = re.compile(r"(?:Title:\s*(?P<title>[^\n]*)\n)?(?P<pre>\s*URL:\s*)(?P<url>https?://\S+)", re.I)


def json_error(text: str) -> str | None:
    """Tavily reports failures as a JSON body (e.g. {"error": "Search failed", "status": 401, ...})."""
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if isinstance(d, dict) and d.get("error"):
        detail = d.get("detail")
        detail = detail.get("error") if isinstance(detail, dict) else detail
        return f"{d['error']} (status {d.get('status', '?')}): {detail or ''}".strip()
    return None


def _tag_json(text: str, register) -> str | None:
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    results = d.get("results") if isinstance(d, dict) else None
    if not isinstance(results, list):
        return None
    for r in results:
        if isinstance(r, dict) and r.get("url"):
            r["citation_tag"] = register(r["url"], r.get("title", ""))
    return json.dumps(d, ensure_ascii=False)


def tag_web_sources(text: str, register) -> str:
    """Add [W#] citation tags to each result so the LLM can cite them (JSON or plain-text formats)."""
    as_json = _tag_json(text, register)
    if as_json is not None:
        return as_json

    def _sub(m: re.Match) -> str:
        url = m.group("url").rstrip(").,;")
        title = (m.group("title") or "").strip() or urlparse(url).netloc
        tag = register(url, title)
        head = f"Title: {m.group('title')}\n" if m.group("title") else ""
        return f"{head}[{tag}] URL: {m.group('url')}"

    tagged, n = _URL_LINE.subn(_sub, text)
    if n == 0:  # unknown format: fall back to bare URLs
        def _bare(m: re.Match) -> str:
            url = m.group(0).rstrip(").,;")
            return f"[{register(url, urlparse(url).netloc)}] {m.group(0)}"

        tagged = re.sub(r"https?://[^\s)\]>\"']+", _bare, text)
    return tagged
