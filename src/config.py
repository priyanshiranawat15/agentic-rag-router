"""Central configuration. Everything comes from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# LangSmith tracing would ship prompts/answers to a third party (and spam 403s if the key is stale).
# Off unless explicitly enabled with ENABLE_LANGSMITH=1.
if os.getenv("ENABLE_LANGSMITH") != "1":
    for _var in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING"):
        os.environ[_var] = "false"


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # --- LLM providers (a provider is "available" only if its key is set) -------------
    google_api_key: str = field(default_factory=lambda: _env("GOOGLE_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-3.8-flash"))
    gemini_lite_model: str = field(
        default_factory=lambda: _env("GEMINI_LITE_MODEL", "gemini-3.5-flash-lite")
    )
    nvidia_api_key: str = field(default_factory=lambda: _env("NVIDIA_API_KEY"))
    nvidia_model: str = field(
        default_factory=lambda: _env("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
    )
    nvidia_base_url: str = field(
        default_factory=lambda: _env("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    )
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL"))
    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY"))
    anthropic_model: str = field(default_factory=lambda: _env("ANTHROPIC_MODEL"))

    # --- RAG -------------------------------------------------------------------------
    chroma_persist_dir: str = field(
        default_factory=lambda: _env("CHROMA_PERSIST_DIR", str(ROOT / "chroma_index"))
    )
    chroma_collection: str = field(default_factory=lambda: _env("CHROMA_COLLECTION", "ai_agents_corpus"))
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    corpus_dir: str = field(default_factory=lambda: _env("CORPUS_DIR", str(ROOT / "data" / "corpus")))
    rag_top_k: int = field(default_factory=lambda: int(_env("RAG_TOP_K", "5")))
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "1000")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "150")))

    # --- Real-time knowledge (Tavily Remote MCP) ---------------------------------------
    tavily_api_key: str = field(default_factory=lambda: _env("TAVILY_API_KEY"))
    tavily_mcp_url: str = field(default_factory=lambda: _env("TAVILY_MCP_URL", "https://mcp.tavily.com/mcp/"))

    # --- Data agent --------------------------------------------------------------------
    sqlite_path: str = field(default_factory=lambda: _env("SQLITE_PATH", str(ROOT / "data" / "papers.db")))

    # --- Orchestration -----------------------------------------------------------------
    max_supervisor_steps: int = field(default_factory=lambda: int(_env("MAX_SUPERVISOR_STEPS", "4")))
    max_tool_steps: int = field(default_factory=lambda: int(_env("MAX_TOOL_STEPS", "4")))
    llm_attempt_timeout_s: int = field(
        default_factory=lambda: int(_env("LLM_ATTEMPT_TIMEOUT_S", "20"))
    )
    worker_timeout_s: int = field(default_factory=lambda: int(_env("WORKER_TIMEOUT_S", "60")))
    finalizer_timeout_s: int = field(default_factory=lambda: int(_env("FINALIZER_TIMEOUT_S", "45")))


settings = Settings()
