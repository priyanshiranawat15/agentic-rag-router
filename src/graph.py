"""LangGraph supervisor orchestration.

            +------------+   next=research|code|data|summary   +---------+
  START --> | supervisor | ----------------------------------> | worker  |
            +------------+ <---------------------------------- +---------+
                  | next=FINISH                (always returns to the supervisor)
                  v
            +------------+
            |  finalize  | --> END   (streams the answer token-by-token)
            +------------+

* The supervisor decides from inspectable state fields (query, history, completed, results, errors, step).
* Every worker is wrapped so an exception or timeout becomes an `errors` entry; the graph keeps going.
* A hard step cap guarantees termination.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from src.agents import code, data, research, summary
from src.agents.base import history_text
from src.config import settings
from src.context import get_context
from src.llm.router import approx_tokens, generate, route, text_of
from src.state import AgentState

WORKERS = {
    "research": research,
    "code": code,
    "data": data,
    "summary": summary,
}
SUPERVISOR_PROMPT = """You are the SUPERVISOR of a multi-agent system. You never answer the user yourself; you
decide which specialist to call next, or FINISH when enough evidence has been gathered.

Specialists (each has different tools):
- research : knowledge questions. Searches a 39-paper corpus on LLM agents/RAG/tool-use/reasoning (RAG) and the
             live web (Tavily). Use for concepts, comparisons, "what does paper X say", and anything current/recent.
- code     : code analysis/generation. Reads this system's own source files, pasted code, and can look up docs.
- data     : structured queries (counts, rankings, aggregates) over a SQLite table describing the corpus papers
             (title, topic, year, pages, chunks).
- summary  : summarise ONE specific paper (by title/arXiv id) or ONE URL, keeping citations.
- FINISH   : no specialist needed (greetings, small talk, trivial rewrite) OR the gathered results already
             answer the question OR specialists failed and retrying would not help.

Routing rule for current software documentation: questions about a current/latest library API, SDK syntax,
release, version or deprecation belong to code. Instruct code to invoke tavily_search itself to verify the
current documentation. Do not outsource that verification to research unless broader non-code research is
also required.

Also classify the query complexity, which controls which LLM tier the specialists get:
- low    : single fact lookup or short answer
- medium : needs a few sources or one tool chain
- high   : multi-part, comparison/synthesis across sources, design/debugging requiring deep reasoning

Respond with ONLY a JSON object, no markdown:
{"next": "research|code|data|summary|FINISH", "complexity": "low|medium|high",
 "instruction": "self-contained task for the specialist (empty if FINISH)", "reason": "one sentence"}
Rules: never choose a specialist already in `completed`. If a specialist failed, do not choose it again."""

FINAL_PROMPT = """You are the FINAL WRITER of a multi-agent system. Compose the answer to the user's question from
the specialist notes below.
- Be accurate and direct. Prefer short paragraphs / bullets over long prose.
- PRESERVE citations: keep the inline tags exactly as they appear in the notes ([S1], [W2], ...). Every factual
  claim that came from a source must carry its tag. Never invent tags or sources.
- If notes conflict or evidence is thin, say so. If a specialist failed, mention briefly what could not be
  checked. If no specialists ran, answer briefly from general knowledge and do not add citation tags."""


# --------------------------------------------------------------------------------------
# Supervisor
# --------------------------------------------------------------------------------------

_CODE_KW = re.compile(r"\b(code|function|python|javascript|bug|implement|script|repo|source|file|class|stack ?trace)\b", re.I)
_DATA_KW = re.compile(r"\b(how many|count|average|avg|most|least|per topic|per year|rank|sql|table|database|number of papers|oldest|newest)\b", re.I)
_SUM_KW = re.compile(r"\b(summari[sz]e|summary|tl;?dr)\b", re.I)
_SMALL_TALK = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|ok|okay)\b[\s!.?]*$", re.I)


def heuristic_decision(state: AgentState) -> dict[str, str]:
    """Deterministic backstop when the supervisor LLM is unavailable or returns junk."""
    q = state["query"]
    done = set(state.get("completed", []))
    words = len(q.split())
    complexity = (
        "high" if words > 45 or re.search(r"\b(compare|trade-?offs?|design|analy[sz]e|why)\b", q, re.I)
        else "low" if words < 9 else "medium"
    )
    if _SMALL_TALK.match(q):
        return {"next": "FINISH", "complexity": "low", "instruction": "", "reason": "heuristic: small talk"}
    order = []
    if _SUM_KW.search(q):
        order.append("summary")
    if _CODE_KW.search(q):
        order.append("code")
    if _DATA_KW.search(q):
        order.append("data")
    order.append("research")
    for name in order:
        if name not in done:
            return {"next": name, "complexity": complexity, "instruction": q,
                    "reason": f"heuristic keyword routing -> {name}"}
    return {"next": "FINISH", "complexity": complexity, "instruction": "", "reason": "heuristic: workers exhausted"}


def _parse_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _digest(state: AgentState) -> str:
    lines = []
    for r in state.get("results", []):
        lines.append(f"- {r['agent']} (ok): {r['answer'][:300].replace(chr(10), ' ')}")
    for e in state.get("errors", []):
        lines.append(f"- {e['agent']} (FAILED): {e['error'][:200]}")
    return "\n".join(lines) or "(none yet)"


async def supervisor_node(state: AgentState) -> dict[str, Any]:
    ctx = get_context()
    step = state.get("step", 0)
    completed = state.get("completed", [])
    decision: dict[str, Any] | None = None
    source = "llm"

    if step >= settings.max_supervisor_steps:
        decision = {"next": "FINISH", "complexity": state.get("complexity", "medium"), "instruction": "",
                    "reason": f"step cap ({settings.max_supervisor_steps}) reached"}
        source = "guard"
    else:
        prompt = (
            f"{history_text(state.get('history'))}User query: {state['query']}\n\n"
            f"completed: {completed}\nstep: {step}\nresults so far:\n{_digest(state)}"
        )
        msgs = [SystemMessage(content=SUPERVISOR_PROMPT), HumanMessage(content=prompt)]
        d = route("supervisor", "classify", "low", approx_tokens(msgs), 120)
        try:
            ai, _ = await generate(d, msgs, temperature=0.0)
            decision = _parse_json(text_of(ai))
            if decision is None:
                raise ValueError("supervisor returned non-JSON output")
        except Exception as exc:  # noqa: BLE001
            decision = heuristic_decision(state)
            source = "heuristic"
            ctx.trace("agent_error", agent="supervisor", error=f"{type(exc).__name__}: {str(exc)[:200]}",
                      recovery="used deterministic keyword router")

    nxt = str(decision.get("next", "FINISH"))
    complexity = decision.get("complexity") if decision.get("complexity") in ("low", "medium", "high") else \
        state.get("complexity", "medium")
    if step > 0 and state.get("complexity"):
        complexity = state["complexity"]  # classify once, on the first decision
    # Guardrails: unknown or already-run workers cannot be chosen again.
    if nxt != "FINISH" and (nxt not in WORKERS or nxt in completed):
        nxt = "FINISH"
        decision["reason"] = f"{decision.get('reason', '')} [guard: invalid/repeated worker -> FINISH]"
    instruction = str(decision.get("instruction") or state["query"])

    ctx.trace(
        "agent_route",
        agent="supervisor",
        to=nxt,
        step=step,
        complexity=complexity,
        reason=decision.get("reason", ""),
        decided_by=source,
        state={"completed": completed, "errors": [e["agent"] for e in state.get("errors", [])]},
        instruction=instruction[:300] if nxt != "FINISH" else "",
    )
    return {"next": nxt, "complexity": complexity, "instruction": instruction, "step": step + 1}


def route_from_supervisor(state: AgentState) -> str:
    return state["next"] if state["next"] in WORKERS else "finalize"


# --------------------------------------------------------------------------------------
# Workers
# --------------------------------------------------------------------------------------


def make_worker(name: str):
    module = WORKERS[name]

    async def worker(state: AgentState) -> dict[str, Any]:
        ctx = get_context()
        ctx.trace("agent_start", agent=name, instruction=state["instruction"][:300])
        try:
            res = await asyncio.wait_for(
                module.run(state["instruction"], state.get("complexity", "medium"), state.get("history")),
                timeout=settings.worker_timeout_s,
            )
            if not res.answer:
                raise RuntimeError("agent returned an empty answer")
            ctx.trace("agent_done", agent=name, model=res.model, tools_used=res.tools_used,
                      answer_chars=len(res.answer))
            return {
                "completed": [name],
                "results": [{"agent": name, "answer": res.answer, "model": res.model,
                             "tools_used": res.tools_used}],
            }
        except Exception as exc:  # noqa: BLE001 - failure isolation: never crash the graph
            msg = f"{type(exc).__name__}: {str(exc)[:300]}" or "timeout"
            ctx.trace("agent_error", agent=name, error=msg, recovery="returned to supervisor")
            return {"completed": [name], "errors": [{"agent": name, "error": msg}]}

    worker.__name__ = f"{name}_node"
    return worker


# --------------------------------------------------------------------------------------
# Finalizer (streams tokens)
# --------------------------------------------------------------------------------------


async def finalize_node(state: AgentState) -> dict[str, Any]:
    ctx = get_context()
    results = state.get("results", [])
    errors = state.get("errors", [])
    notes = "\n\n".join(f"### Notes from {r['agent'].upper()} agent\n{r['answer']}" for r in results) or \
        "(no specialist ran)"
    if errors:
        notes += "\n\n### Failed specialists\n" + "\n".join(f"- {e['agent']}: {e['error']}" for e in errors)
    tags = ", ".join(sorted(ctx.citations)) or "(none)"
    human = (
        f"{history_text(state.get('history'))}User question: {state['query']}\n\n"
        f"Valid citation tags this turn: {tags}\n\n{notes}"
    )
    msgs = [SystemMessage(content=FINAL_PROMPT), HumanMessage(content=human)]
    d = route("finalizer", "final", state.get("complexity", "medium"), approx_tokens(msgs), 700)
    try:
        ai, profile = await asyncio.wait_for(
            generate(d, msgs, stream_tokens=True, temperature=0.3),
            timeout=settings.finalizer_timeout_s,
        )
        answer = text_of(ai)
    except Exception as exc:  # noqa: BLE001
        ctx.trace("agent_error", agent="finalizer", error=f"{type(exc).__name__}: {str(exc)[:300]}",
                  recovery="emitted raw specialist notes")
        answer = notes
        ctx.token(answer)

    for tag in ctx.cited_tags(answer):
        ctx.emit("citation", **ctx.citations[tag])
    return {"final_answer": answer}


# --------------------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------------------


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("supervisor", supervisor_node)
    for name in WORKERS:
        g.add_node(name, make_worker(name))
        g.add_edge(name, "supervisor")
    g.add_node("finalize", finalize_node)
    g.set_entry_point("supervisor")
    g.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {**{n: n for n in WORKERS}, "finalize": "finalize"},
    )
    g.add_edge("finalize", END)
    return g.compile()


graph = build_graph()
