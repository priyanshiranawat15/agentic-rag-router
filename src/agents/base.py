"""Shared machinery for tool-using worker agents: routed LLM calls + a bounded tool loop."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage

from src.config import settings
from src.context import get_context
from src.llm.router import approx_tokens, generate, route, text_of
from src.tools import mcp_tavily


@dataclass
class AgentResult:
    agent: str
    answer: str
    model: str = ""
    tools_used: list[str] = field(default_factory=list)


def history_text(history: list[dict[str, str]] | None, limit: int = 6) -> str:
    if not history:
        return ""
    lines = [f"{h.get('role', 'user')}: {h.get('content', '')[:600]}" for h in history[-limit:]]
    return "Conversation so far:\n" + "\n".join(lines) + "\n\n"


async def run_tool_agent(
    agent: str,
    task: str,
    system_prompt: str,
    instruction: str,
    tools: list[Any],
    complexity: str,
    history: list[dict[str, str]] | None = None,
) -> AgentResult:
    """Route -> call LLM with tools -> execute tool calls -> repeat (bounded) -> final text."""
    by_name = {t.name: t for t in tools}
    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=history_text(history) + instruction),
    ]
    # One routing decision per agent run; the estimate includes headroom for tool output.
    decision = route(
        agent=agent,
        task=task,
        complexity=complexity,
        est_input_tokens=approx_tokens(messages) + 2500,
        est_output_tokens=700,
    )
    used: list[str] = []
    profile = decision.chosen
    for step in range(settings.max_tool_steps + 1):
        last = step == settings.max_tool_steps
        if last:
            messages.append(
                HumanMessage(content="Tool budget exhausted. Write your final answer now using what you have.")
            )
        ai, profile = await generate(decision, messages, tools=None if last or not tools else tools)
        messages.append(ai)
        calls = getattr(ai, "tool_calls", None) or []
        if not calls or last:
            return AgentResult(agent, text_of(ai).strip(), profile.label, used)
        for call in calls:
            name, args = call["name"], call.get("args", {})
            used.append(name)
            output = await exec_tool(agent, by_name.get(name), name, args)
            messages.append(ToolMessage(content=output, tool_call_id=call["id"], name=name))
    return AgentResult(agent, "", profile.label if profile else "", used)  # pragma: no cover


async def exec_tool(agent: str, tool: Any, name: str, args: dict[str, Any]) -> str:
    ctx = get_context()
    is_mcp = "tavily" in name.lower()
    mcp_failure_key = (agent, name)
    t = time.perf_counter()
    err = None
    if is_mcp and mcp_failure_key in ctx.failed_mcp_tools:
        out, err = (
            f"TOOL ERROR: {name} was rate-limited earlier in this turn; do not retry.",
            "suppressed after earlier rate limit",
        )
    elif tool is None:
        out, err = f"Unknown tool '{name}'.", "unknown tool"
    else:
        try:
            raw = await tool.ainvoke(args)
            out = mcp_tavily.flatten_result(raw)
            if is_mcp:
                err = mcp_tavily.json_error(out)
                if err:
                    err = err.replace(settings.tavily_api_key, "***") if settings.tavily_api_key else err
                    out = f"TOOL ERROR: {err}"
                    if "status 429" in err.lower() or "rate limit" in err.lower():
                        ctx.failed_mcp_tools.add(mcp_failure_key)
                else:
                    out = mcp_tavily.tag_web_sources(out, ctx.register_web)
        except Exception as exc:  # noqa: BLE001 - tool failure is data for the agent, not a crash
            err = f"{type(exc).__name__}: {str(exc)[:200]}"
            if settings.tavily_api_key:
                err = err.replace(settings.tavily_api_key, "***")
            out = f"TOOL ERROR: {err}"
    out = out[:12_000]
    ctx.trace(
        "mcp_tool_call" if is_mcp else "tool_call",
        agent=agent,
        tool=name,
        server="tavily-remote-mcp" if is_mcp else "local",
        args=json.dumps(args, default=str)[:300],
        latency_ms=round((time.perf_counter() - t) * 1000),
        result_chars=len(out),
        error=err,
    )
    return out


# Backwards-compatible alias for any local callers that imported the private helper.
_exec_tool = exec_tool
