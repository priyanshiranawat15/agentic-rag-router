import asyncio
import dataclasses

from langchain_core.messages import AIMessage, HumanMessage

from src.context import TurnContext, set_context
from src.llm import router
from src.llm.router import build_profiles, generate, route


def profiles(monkeypatch, google=True, nvidia=True):
    monkeypatch.setattr(router, "settings", dataclasses.replace(
        router.settings, google_api_key="x" if google else "", nvidia_api_key="y" if nvidia else "",
        openai_api_key="", anthropic_api_key=""))
    return build_profiles()


def test_cheap_task_goes_to_cheapest_model(monkeypatch):
    d = route("supervisor", "classify", "low", 500, 100, profiles(monkeypatch), emit=False)
    assert d.chosen.key == "gemini_lite" and d.dimension == "cost"


def test_hard_task_needs_frontier_capability(monkeypatch):
    d = route("research", "research", "high", 3000, 700, profiles(monkeypatch), emit=False)
    assert d.chosen.provider == "nvidia" and d.dimension == "capability"
    assert any(not c["eligible"] and "capability" in c["why"] for c in d.candidates)


def test_providers_actually_differ_across_tasks(monkeypatch):
    ps = profiles(monkeypatch)
    by_task = {t: route("a", t, c, 2000, 600, ps, emit=False).chosen.provider
               for t, c in [("classify", "low"), ("research", "medium"), ("code", "medium"),
                            ("final", "medium"), ("data", "medium")]}
    assert by_task["classify"] == "gemini" and by_task["final"] == "gemini" and by_task["data"] == "gemini"
    assert by_task["research"] == "nvidia" and by_task["code"] == "nvidia"
    # a low-complexity lookup does not need the big model -> cost wins
    assert route("a", "research", "low", 2000, 600, ps, emit=False).chosen.provider == "gemini"


def test_long_context_excludes_small_window_models(monkeypatch):
    d = route("finalizer", "final", "medium", 150_000, 700, profiles(monkeypatch), emit=False)
    assert d.chosen.provider == "gemini"  # nvidia (128k window) is excluded by context regardless
    assert any("exceeds context" in c["why"] for c in d.candidates)
    # nothing can reach capability 5 inside 150k tokens -> best model whose window fits
    d = route("finalizer", "final", "high", 150_000, 700, profiles(monkeypatch), emit=False)
    assert d.chosen.provider == "gemini" and d.dimension == "capability"


def test_missing_provider_is_never_chosen(monkeypatch):
    d = route("research", "research", "high", 2000, 600, profiles(monkeypatch, nvidia=False), emit=False)
    assert d.chosen.provider == "gemini"  # best available even though capability < required
    assert d.dimension == "capability"


def test_no_keys(monkeypatch):
    d = route("x", "final", "low", 100, 100, profiles(monkeypatch, False, False), emit=False)
    assert d.chosen is None and d.dimension == "none"


def test_timed_out_provider_falls_back_within_attempt_budget(monkeypatch):
    ps = profiles(monkeypatch)
    monkeypatch.setattr(router, "settings", dataclasses.replace(router.settings, llm_attempt_timeout_s=1))

    class FakeModel:
        def __init__(self, provider):
            self.provider = provider

        async def ainvoke(self, messages):
            if self.provider == "gemini":
                await asyncio.sleep(2)
            return AIMessage(content="fallback answer")

    monkeypatch.setattr(router, "build_chat_model", lambda p, temperature=0.2: FakeModel(p.provider))

    async def scenario():
        ctx = TurnContext()
        set_context(ctx)
        decision = route("finalizer", "final", "medium", 500, 100, ps)
        msg, used = await generate(decision, [HumanMessage(content="answer")])
        return ctx, msg, used

    ctx, msg, used = asyncio.run(scenario())
    assert msg.content == "fallback answer" and used.provider == "nvidia"
    assert "gemini" in ctx.failed_providers
