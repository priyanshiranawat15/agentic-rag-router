"""LangGraph state schema (documented in docs/architecture.md).

The supervisor routes purely on these fields: `completed`, `results`, `errors`, `step`,
`complexity` and the user's query/history. Reducers (operator.add) make worker outputs
append-only so a failed worker can never erase another worker's work.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    query: str  # the user's question for this turn
    history: list[dict[str, str]]  # prior turns [{role, content}], supplied by the client
    complexity: str  # low | medium | high (set by supervisor on step 0, drives LLM routing)
    next: str  # supervisor decision: research | code | data | summary | FINISH
    instruction: str  # sub-task text handed to the chosen worker
    step: int  # number of supervisor decisions so far (bounded by MAX_SUPERVISOR_STEPS)
    completed: Annotated[list[str], operator.add]  # workers that have run (success or failure)
    results: Annotated[list[dict[str, Any]], operator.add]  # {agent, answer, model, tools_used}
    errors: Annotated[list[dict[str, Any]], operator.add]  # {agent, error}
    final_answer: str
