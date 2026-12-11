"""Hybrid cost + capability LLM router with an inspectable decision record.

The router never hard-codes "agent X uses model Y". For every generation call it:

1. derives a *required capability level* (1-5) from the task kind and the complexity the
   supervisor assigned to the query,
2. derives a *required context window* from the estimated prompt size,
3. filters the configured model profiles (only providers whose API key is present exist),
4. picks the cheapest eligible profile by estimated USD cost (+ a small latency penalty),
5. emits an `llm_route` trace event listing every candidate, why it was or was not eligible,
   and which routing dimension (cost / capability / context / hybrid) decided the outcome.

If the chosen provider errors at call time, the remaining eligible candidates are tried in
order (also traced), so a provider outage degrades gracefully instead of failing the turn.
"""
from __future__ import annotations

import asyncio
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from src.config import settings
from src.context import get_context

# --------------------------------------------------------------------------------------
# Model profiles
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelProfile:
    key: str
    provider: str  # gemini | nvidia | openai | anthropic
    model_id: str
    capability: int  # 1 (classification-grade) .. 5 (frontier reasoning)
    context_tokens: int
    price_in: float  # USD per 1M input tokens (planning estimate, see docs/evaluation.md)
    price_out: float  # USD per 1M output tokens
    latency: str  # fast | medium | slow
    available: bool

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model_id}"


def _price(key: str, side: str, default: float) -> float:
    return float(os.getenv(f"PRICE_{key.upper()}_{side}", default))


def build_profiles() -> list[ModelProfile]:
    """Profiles are built from settings so a TA can swap model IDs through env vars only."""
    s = settings
    profiles = [
        # Prices checked 2026-10-15 on https://ai.google.dev/gemini-api/docs/pricing
        # (paid Standard tier). Flash is the introductory rate through 2026-12-31.
        # The NVIDIA build.nvidia.com trial does not publish a token price and bills $0;
        # 0.80/4.00 sits just above Gemini Flash so cost routing still prefers Gemini
        # when both models clear the capability bar.
        ModelProfile(
            "gemini_lite", "gemini", s.gemini_lite_model, 2, 1_000_000,
            _price("gemini_lite", "IN", 0.30), _price("gemini_lite", "OUT", 2.50), "fast",
            bool(s.google_api_key),
        ),
        ModelProfile(
            "gemini_flash", "gemini", s.gemini_model, 3, 1_000_000,
            _price("gemini_flash", "IN", 0.75), _price("gemini_flash", "OUT", 3.75), "fast",
            bool(s.google_api_key),
        ),
        ModelProfile(
            "nvidia_ultra", "nvidia", s.nvidia_model, 5, 128_000,
            _price("nvidia_ultra", "IN", 0.80), _price("nvidia_ultra", "OUT", 4.00), "slow",
            bool(s.nvidia_api_key),
        ),
    ]
    if s.openai_api_key and s.openai_model:
        profiles.append(
            ModelProfile(
                "openai_frontier", "openai", s.openai_model, 5, 400_000,
                _price("openai_frontier", "IN", 5.00), _price("openai_frontier", "OUT", 20.00),
                "medium", True,
            )
        )
    if s.anthropic_api_key and s.anthropic_model:
        profiles.append(
            ModelProfile(
                "anthropic_sonnet", "anthropic", s.anthropic_model, 5, 200_000,
                _price("anthropic_sonnet", "IN", 3.00), _price("anthropic_sonnet", "OUT", 15.00),
                "medium", True,
            )
        )
    return profiles


# --------------------------------------------------------------------------------------
# Routing policy
# --------------------------------------------------------------------------------------

# Capability the *task* needs when the query is of medium complexity.
BASE_CAPABILITY = {
    "classify": 1,  # supervisor routing / complexity triage
    "summary": 2,  # compress text that is already in the prompt
    "research": 4,  # multi-source grounded answering with multi-step tool calls
    "data": 3,  # text-to-SQL + interpretation
    "final": 3,  # final synthesis across worker notes
    "code": 4,  # code analysis / generation
}
COMPLEXITY_DELTA = {"low": -1, "medium": 0, "high": 2}
LATENCY_PENALTY = {"fast": 0.0, "medium": 0.0002, "slow": 0.0005}  # USD-equivalent per call


@dataclass
class RouteDecision:
    agent: str
    task: str
    complexity: str
    required_capability: int
    est_input_tokens: int
    est_output_tokens: int
    chosen: ModelProfile | None
    dimension: str
    reason: str
    candidates: list[dict[str, Any]] = field(default_factory=list)
    fallbacks: list[ModelProfile] = field(default_factory=list)

    def to_trace(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "task": self.task,
            "complexity": self.complexity,
            "required_capability": self.required_capability,
            "est_input_tokens": self.est_input_tokens,
            "provider": self.chosen.provider if self.chosen else None,
            "model": self.chosen.model_id if self.chosen else None,
            "dimension": self.dimension,
            "reason": self.reason,
            "candidates": self.candidates,
        }


def _est_cost(p: ModelProfile, tin: int, tout: int) -> float:
    return (tin * p.price_in + tout * p.price_out) / 1_000_000


def route(
    agent: str,
    task: str,
    complexity: str = "medium",
    est_input_tokens: int = 2_000,
    est_output_tokens: int = 600,
    profiles: list[ModelProfile] | None = None,
    emit: bool = True,
) -> RouteDecision:
    profiles = profiles if profiles is not None else build_profiles()
    ctx = get_context()
    failed_providers = ctx.failed_providers if emit else set()
    complexity = complexity if complexity in COMPLEXITY_DELTA else "medium"
    required = max(1, min(5, BASE_CAPABILITY.get(task, 3) + COMPLEXITY_DELTA[complexity]))

    available = [p for p in profiles if p.available and p.provider not in failed_providers]
    rows: list[dict[str, Any]] = []
    eligible: list[tuple[float, ModelProfile]] = []
    for p in profiles:
        cost = _est_cost(p, est_input_tokens, est_output_tokens)
        row: dict[str, Any] = {
            "model": p.label,
            "capability": p.capability,
            "est_cost_usd": round(cost, 6),
            "eligible": False,
            "why": "",
        }
        if not p.available:
            row["why"] = "provider API key not configured"
        elif p.provider in failed_providers:
            row["why"] = "provider failed earlier in this turn"
        elif p.capability < required:
            row["why"] = f"capability {p.capability} < required {required}"
        elif est_input_tokens > p.context_tokens * 0.8:
            row["why"] = f"prompt ~{est_input_tokens} tok exceeds context window"
        else:
            row["eligible"] = True
            row["why"] = "meets capability + context requirements"
            eligible.append((cost + LATENCY_PENALTY[p.latency], p))
        rows.append(row)

    eligible.sort(key=lambda t: (t[0], -t[1].capability))
    chosen: ModelProfile | None = None
    fallbacks: list[ModelProfile] = []
    if eligible:
        chosen = eligible[0][1]
        fallbacks = [p for _, p in eligible[1:]]
    elif available:
        # Nothing satisfies the requirement: prefer models whose context window fits, then the most capable.
        fits = [p for p in available if est_input_tokens <= p.context_tokens * 0.8]
        pool = fits or available
        chosen = max(pool, key=lambda p: p.capability)
        fallbacks = [p for p in sorted(available, key=lambda p: -p.capability) if p is not chosen]
    if chosen is not None and eligible:
        # Capability-ordered backups so an outage of the best-fit model still yields an answer.
        fallbacks += sorted(
            (p for p in available if p is not chosen and p not in fallbacks), key=lambda p: -p.capability
        )

    # ---- which dimension decided? ------------------------------------------------------
    if chosen is None:
        dimension, reason = "none", "No LLM provider configured: set GOOGLE_API_KEY and/or NVIDIA_API_KEY."
    elif not eligible:
        ctx_limited = est_input_tokens > max(p.context_tokens for p in available) * 0.8
        dimension = "capability"
        reason = (
            f"No configured model reaches required capability {required}"
            f"{' within the prompt size' if ctx_limited else ''}; using the most capable model that fits "
            f"({chosen.label}, cap {chosen.capability})."
        )
    else:
        c_chosen = _est_cost(chosen, est_input_tokens, est_output_tokens)
        # Only cheaper models matter: they explain why the router did NOT simply take the cheapest.
        cheaper_excluded = [
            r for p, r in zip(profiles, rows)
            if p.available and not r["eligible"] and _est_cost(p, est_input_tokens, est_output_tokens) < c_chosen
        ]
        by_cap = any(r["why"].startswith("capability") for r in cheaper_excluded)
        by_ctx = any(r["why"].startswith("prompt") for r in cheaper_excluded)
        dimension = "hybrid" if (by_cap and by_ctx) else "context" if by_ctx else "capability" if by_cap else "cost"
        names = ", ".join(r["model"] for r in cheaper_excluded)
        if dimension == "cost":
            reason = (
                f"{task}/{complexity} needs capability >= {required}; {chosen.label} is the cheapest "
                f"eligible model (~${c_chosen:.5f}/call)."
            )
        elif dimension == "context":
            reason = (
                f"Prompt (~{est_input_tokens} tok) exceeds the context window of cheaper models ({names}); "
                f"{chosen.label} is the cheapest long-context option."
            )
        elif dimension == "capability":
            reason = (
                f"{task}/{complexity} needs capability >= {required}; cheaper models ({names}) score lower, "
                f"so {chosen.label} (cap {chosen.capability}) is the cheapest model that qualifies."
            )
        else:
            reason = (
                f"Capability (>= {required}) and context (~{est_input_tokens} tok) constraints both excluded "
                f"cheaper models ({names}); {chosen.label} is the cheapest satisfying both."
            )

    decision = RouteDecision(
        agent=agent,
        task=task,
        complexity=complexity,
        required_capability=required,
        est_input_tokens=est_input_tokens,
        est_output_tokens=est_output_tokens,
        chosen=chosen,
        dimension=dimension,
        reason=reason,
        candidates=rows,
        fallbacks=fallbacks,
    )
    if emit:
        ctx.trace("llm_route", **decision.to_trace())
        ctx.llm_decisions.append(decision.to_trace())
    return decision


# --------------------------------------------------------------------------------------
# Model construction + invocation
# --------------------------------------------------------------------------------------

_MODEL_CACHE: dict[str, Any] = {}


def build_chat_model(p: ModelProfile, temperature: float = 0.2) -> Any:
    cache_key = f"{p.key}:{temperature}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    s = settings
    if p.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        # Gemini 3 guidance: leave temperature at the provider default (lower values can degrade output).
        # Free tier is 15 requests/minute per model; retry through the short 429 window.
        model = ChatGoogleGenerativeAI(model=p.model_id, google_api_key=s.google_api_key, max_retries=1)
    elif p.provider == "nvidia":
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(
            model=p.model_id, api_key=s.nvidia_api_key, base_url=s.nvidia_base_url,
            temperature=temperature, max_retries=0, timeout=s.llm_attempt_timeout_s, stream_usage=True,
            # Lightning reasons by default (~3.5 min before the first answer token),
            # which blows past Cloud Run's 300s request limit.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    elif p.provider == "openai":
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(model=p.model_id, api_key=s.openai_api_key, max_retries=1)
    elif p.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        model = ChatAnthropic(
            model=p.model_id, api_key=s.anthropic_api_key, temperature=temperature, max_retries=1
        )
    else:  # pragma: no cover
        raise ValueError(f"unknown provider {p.provider}")
    _MODEL_CACHE[cache_key] = model
    return model


def text_of(msg: Any) -> str:
    """Flatten message content (str or list of content blocks) into plain text."""
    content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def approx_tokens(messages: list[BaseMessage] | str) -> int:
    if isinstance(messages, str):
        return max(1, len(messages) // 4)
    return max(1, sum(len(text_of(m)) for m in messages) // 4)


def _record_usage(decision: RouteDecision, profile: ModelProfile, msg: AIMessage | None, dur: float) -> None:
    ctx = get_context()
    um = getattr(msg, "usage_metadata", None) or {}
    tin = int(um.get("input_tokens", 0) or 0)
    tout = int(um.get("output_tokens", 0) or 0)
    if tin == 0 and tout == 0 and msg is not None:
        # Some streaming providers omit usage. Fall back to the router's prompt
        # estimate and a character estimate of the answer so cost is not silently $0.
        tin = decision.est_input_tokens
        tout = approx_tokens(text_of(msg))
    cost = _est_cost(profile, tin, tout)
    entry = {
        "agent": decision.agent,
        "task": decision.task,
        "provider": profile.provider,
        "model": profile.model_id,
        "input_tokens": tin,
        "output_tokens": tout,
        "est_cost_usd": round(cost, 6),
        "latency_s": round(dur, 3),
    }
    ctx.usage.append(entry)
    ctx.llm_ms += dur * 1000
    ctx.trace("llm_usage", **entry)


async def generate(
    decision: RouteDecision,
    messages: list[BaseMessage],
    tools: list[Any] | None = None,
    stream_tokens: bool = False,
    temperature: float = 0.2,
) -> tuple[AIMessage, ModelProfile]:
    """Invoke the routed model, falling back through eligible candidates on provider errors."""
    ctx = get_context()
    order = ([decision.chosen] if decision.chosen else []) + list(decision.fallbacks)
    if not order:
        raise RuntimeError(decision.reason)
    last_exc: Exception | None = None
    for i, profile in enumerate(order):
        if profile.provider in ctx.failed_providers:
            continue
        if i > 0:
            ctx.trace(
                "llm_route",
                agent=decision.agent,
                task=decision.task,
                provider=profile.provider,
                model=profile.model_id,
                dimension="fallback",
                reason=f"Previous provider failed ({type(last_exc).__name__}: {str(last_exc)[:160]}); "
                f"retrying on {profile.label}.",
            )
        t = time.perf_counter()
        try:
            model = build_chat_model(profile, temperature)
            if tools:
                model = model.bind_tools(tools)
            async def invoke() -> AIMessage:
                if stream_tokens:
                    full: Any = None
                    async for chunk in model.astream(messages):
                        piece = text_of(chunk)
                        if piece:
                            ctx.token(piece)
                        full = chunk if full is None else full + chunk
                    if full is None:
                        raise RuntimeError("empty stream")
                    return full
                return await model.ainvoke(messages)

            async with asyncio.timeout(settings.llm_attempt_timeout_s):
                msg = await invoke()
            _record_usage(decision, profile, msg, time.perf_counter() - t)
            return msg, profile
        except Exception as exc:  # noqa: BLE001 - provider SDKs raise many exception types
            last_exc = exc
            ctx.failed_providers.add(profile.provider)
            ctx.trace(
                "provider_failure",
                agent=decision.agent,
                task=decision.task,
                provider=profile.provider,
                model=profile.model_id,
                error=f"{type(exc).__name__}: {str(exc)[:200]}",
                recovery="trying next eligible provider",
            )
            if stream_tokens and ctx.first_token_at is not None and i + 1 < len(order):
                # Tokens already reached the browser; tell the UI the stream restarts.
                ctx.emit("reset", reason="provider failed mid-stream")
                ctx.first_token_at = None
    raise RuntimeError(f"All providers failed for {decision.agent}/{decision.task}: {last_exc}")


def profiles_summary() -> list[dict[str, Any]]:
    return [asdict(p) | {"label": p.label} for p in build_profiles()]
