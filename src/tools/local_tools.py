"""Local (non-MCP) tools. Each agent receives a *different* subset of these."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from langchain_core.tools import tool

from src.config import ROOT, settings
from src.rag import retriever

# --------------------------------------------------------------------------------------
# Research Agent: RAG search over the vector store
# --------------------------------------------------------------------------------------


@tool
async def rag_search(query: str, k: int = 5) -> str:
    """Semantic search over the indexed corpus of 39 AI-agent / RAG / LLM research papers.

    Returns the top-k chunks, each prefixed with a citation tag like [S1] plus paper title,
    arXiv id and page. Cite claims with those tags.
    """
    import asyncio

    k = max(1, min(int(k), 8))
    hits = await asyncio.to_thread(retriever.retrieve, query, k)
    if not hits:
        return "No relevant chunks found in the corpus."
    return retriever.format_context(hits)


# --------------------------------------------------------------------------------------
# Summary Agent: ordered chunks of one paper
# --------------------------------------------------------------------------------------


@tool
async def fetch_paper(arxiv_id: str, max_chunks: int = 12) -> str:
    """Fetch evenly-sampled chunks of ONE paper from the corpus in reading order, for summarization.

    `arxiv_id` looks like '2210.03629'. Each chunk is prefixed with its citation tag like [S1].
    """
    import asyncio

    arxiv_id = arxiv_id.strip().lower().replace("arxiv:", "")
    max_chunks = max(3, min(int(max_chunks), 20))
    hits = await asyncio.to_thread(retriever.fetch_paper_chunks, arxiv_id, max_chunks)
    if not hits:
        return f"Paper {arxiv_id} is not in the corpus. Use find_paper_id to look it up by title."
    return retriever.format_context(hits)


@tool
async def find_paper_id(title_keywords: str) -> str:
    """Look up corpus papers by title keywords. Returns matching arXiv ids and titles."""
    words = [w for w in re.findall(r"[a-z0-9\-]+", title_keywords.lower()) if len(w) > 1]
    if not words:
        return "Provide at least one keyword."
    con = _connect_ro()
    try:
        where = " AND ".join(["lower(title) LIKE ?"] * len(words))
        rows = con.execute(
            f"SELECT arxiv_id, title FROM papers WHERE {where} LIMIT 8", [f"%{w}%" for w in words]
        ).fetchall()
    finally:
        con.close()
    if not rows:
        return "No paper title matches those keywords."
    return "\n".join(f"{a}: {t}" for a, t in rows)


# --------------------------------------------------------------------------------------
# Data Agent: read-only SQL over the SQLite metadata DB
# --------------------------------------------------------------------------------------

MAX_ROWS = 50
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex)\b", re.I
)


def _connect_ro() -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{settings.sqlite_path}?mode=ro", uri=True)
    con.execute("PRAGMA query_only = ON")
    return con


def validate_select(sql: str) -> str:
    """Return a cleaned single SELECT statement or raise ValueError."""
    stmt = sql.strip().rstrip(";").strip()
    if ";" in stmt:
        raise ValueError("Only a single statement is allowed.")
    if not re.match(r"^(select|with)\b", stmt, re.I):
        raise ValueError("Only SELECT queries are allowed.")
    if _FORBIDDEN.search(stmt):
        raise ValueError("Query contains a forbidden keyword; the database is read-only.")
    return stmt


@tool
async def sql_schema() -> str:
    """Describe the SQLite database (tables, columns, and a few sample rows)."""
    con = _connect_ro()
    try:
        out = []
        for (name, ddl) in con.execute("SELECT name, sql FROM sqlite_master WHERE type='table'"):
            out.append(ddl)
            rows = con.execute(f"SELECT * FROM {name} LIMIT 3").fetchall()
            out.append(f"-- sample rows from {name}: {rows}")
        return "\n".join(out)
    finally:
        con.close()


@tool
async def run_sql(query: str) -> str:
    """Run ONE read-only SELECT query against the papers database and return rows (max 50)."""
    try:
        stmt = validate_select(query)
    except ValueError as exc:
        return f"REJECTED: {exc}"
    con = _connect_ro()
    try:
        cur = con.execute(stmt)
        cols = [c[0] for c in cur.description or []]
        rows = cur.fetchmany(MAX_ROWS)
        header = " | ".join(cols)
        body = "\n".join(" | ".join(str(v) for v in r) for r in rows)
        more = "\n(truncated to 50 rows)" if len(rows) == MAX_ROWS else ""
        return f"{header}\n{body}{more}" if rows else f"{header}\n(0 rows)"
    except sqlite3.Error as exc:
        return f"SQL ERROR: {exc}"
    finally:
        con.close()


# --------------------------------------------------------------------------------------
# Code Agent: read-only browsing of this project's own source tree
# --------------------------------------------------------------------------------------

_CODE_DIRS = ["src", "scripts", "static", "tests", "docs"]
_CODE_FILES = ["main.py", "Dockerfile", "requirements.txt", "README.md"]
_CODE_EXT = {".py", ".js", ".html", ".css", ".md", ".txt", ".csv", ".toml", ".json", ""}


def _allowed_files() -> list[Path]:
    files: list[Path] = [ROOT / f for f in _CODE_FILES if (ROOT / f).exists()]
    for d in _CODE_DIRS:
        base = ROOT / d
        if base.exists():
            files += [
                p for p in sorted(base.rglob("*"))
                if p.is_file() and p.suffix in _CODE_EXT and "__pycache__" not in p.parts
            ]
    return files


def _resolve(rel: str) -> Path | None:
    p = (ROOT / rel).resolve()
    return p if p in {f.resolve() for f in _allowed_files()} else None


@tool
async def list_code_files() -> str:
    """List the source files of the project this system is built from (read-only)."""
    return "\n".join(str(p.relative_to(ROOT)) for p in _allowed_files())


@tool
async def read_code_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
    """Read lines [start_line, end_line] of a project file (max 250 lines), with line numbers."""
    p = _resolve(path)
    if p is None:
        return f"File '{path}' is not available. Call list_code_files first."
    lines = p.read_text(errors="replace").splitlines()
    start = max(1, int(start_line))
    end = min(len(lines), int(end_line), start + 249)
    body = "\n".join(f"{i:>4}| {lines[i - 1]}" for i in range(start, end + 1))
    return f"{path} (lines {start}-{end} of {len(lines)})\n{body}"


@tool
async def grep_code(pattern: str) -> str:
    """Regex search across project source files. Returns up to 40 'path:line: text' matches."""
    try:
        rx = re.compile(pattern, re.I)
    except re.error as exc:
        return f"Invalid regex: {exc}"
    out: list[str] = []
    for p in _allowed_files():
        for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            if rx.search(line):
                out.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()[:160]}")
                if len(out) >= 40:
                    return "\n".join(out)
    return "\n".join(out) or "No matches."
