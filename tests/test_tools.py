import asyncio
import json

import pytest

from src.agents import code
from src.agents.base import AgentResult, exec_tool
from src.context import TurnContext, set_context
from src.tools.local_tools import validate_select
from src.tools.mcp_tavily import tag_web_sources


@pytest.mark.parametrize("sql", ["DROP TABLE papers", "select 1; select 2", "delete from papers",
                                 "SELECT * FROM papers; DROP TABLE papers", "pragma table_info(papers)",
                                 "with x as (select 1) insert into papers select * from x"])
def test_sql_guard_rejects(sql):
    with pytest.raises(ValueError):
        validate_select(sql)


def test_sql_guard_accepts():
    assert validate_select("SELECT topic, COUNT(*) FROM papers GROUP BY topic;").startswith("SELECT")


def test_tavily_url_tagging():
    seen = {}

    def reg(url, title):
        seen[url] = title
        return f"W{len(seen)}"

    out = tag_web_sources("Title: LangGraph 1.0\nURL: https://a.com/x\nContent: hi\n\nTitle: B\nURL: https://b.com\n", reg)
    assert "[W1] URL: https://a.com/x" in out and "[W2] URL: https://b.com" in out
    assert seen["https://a.com/x"] == "LangGraph 1.0"


def test_tavily_json_results_tagged_and_errors_detected():
    from src.tools.mcp_tavily import json_error

    seen = {}

    def reg(url, title):
        seen[url] = title
        return f"W{len(seen)}"

    body = json.dumps({"results": [{"title": "T", "url": "https://x.org/a", "content": "c"}]})
    out = json.loads(tag_web_sources(body, reg))
    assert out["results"][0]["citation_tag"] == "W1"
    err = json_error('{"error":"Search failed","status":401,"detail":{"error":"Unauthorized"}}')
    assert err and "401" in err and "Unauthorized" in err
    assert json_error(body) is None


def test_code_agent_deterministically_uses_shared_mcp_for_current_docs(monkeypatch):
    calls = []
    captured = {}

    class FakeSearch:
        name = "tavily_search"

        async def ainvoke(self, args):
            calls.append(args)
            return json.dumps({"results": [{"title": "LangGraph", "url": "https://example.test/docs"}]})

    async def fake_tools():
        return [FakeSearch()]

    async def fake_agent(agent, task, system_prompt, instruction, tools, complexity, history):
        captured["instruction"] = instruction
        return AgentResult(agent=agent, answer="ok")

    monkeypatch.setattr(code, "get_tools", fake_tools)
    monkeypatch.setattr(code, "run_tool_agent", fake_agent)

    async def scenario():
        ctx = TurnContext()
        set_context(ctx)
        await code.run("Use the latest LangGraph API documentation", "medium")
        await asyncio.sleep(0)
        events = []
        while not ctx.queue.empty():
            events.append(ctx.queue.get_nowait())
        return events

    events = asyncio.run(scenario())
    assert calls and "Current documentation retrieved by the Code agent" in captured["instruction"]
    assert any(
        e and e["event"] == "trace" and e["data"].get("kind") == "mcp_tool_call"
        and e["data"].get("agent") == "code" and e["data"].get("tool") == "tavily_search"
        for e in events
    )


def test_tavily_rate_limit_is_suppressed_per_agent_not_globally():
    class RateLimitedSearch:
        name = "tavily_search"

        def __init__(self):
            self.calls = 0

        async def ainvoke(self, args):
            self.calls += 1
            return '{"error":"Search failed","status":429,"detail":"rate limited"}'

    async def scenario():
        ctx = TurnContext()
        set_context(ctx)
        tool = RateLimitedSearch()
        await exec_tool("research", tool, tool.name, {"query": "one"})
        await exec_tool("research", tool, tool.name, {"query": "two"})
        await exec_tool("code", tool, tool.name, {"query": "three"})
        return tool.calls

    # Research's duplicate call is suppressed, but Code still gets its own invocation.
    assert asyncio.run(scenario()) == 2
