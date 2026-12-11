"""Run the full app with deterministic FAKE LLMs (no API keys) to try the UI/SSE/trace plumbing.

    python scripts/demo_server_fake_llm.py   # http://127.0.0.1:8000

Answers are canned; retrieval, graph, routing decisions, tracing and citations are real.
"""
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn  # noqa: E402

from src.llm import router  # noqa: E402
from tests.fakes import FakeChat  # noqa: E402

router.settings = dataclasses.replace(router.settings, google_api_key="fake", nvidia_api_key="fake")
router.build_chat_model = lambda profile, temperature=0.2: FakeChat(profile.provider, profile.model_id)

from src.app import app  # noqa: E402

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
