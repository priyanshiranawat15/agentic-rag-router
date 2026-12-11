"""RAG ingestion: load PDFs -> clean -> chunk (page-aware) -> embed -> Chroma (+ SQLite stats).

Chunking strategy
-----------------
* Documents are split *per PDF page* first so every chunk keeps an exact page number.
* Within a page we use RecursiveCharacterTextSplitter (paragraph > line > sentence > word)
  with chunk_size=1000 chars and chunk_overlap=150 chars (~250 / ~40 tokens).
* Chunk IDs are deterministic: "<arxiv_id>:p<page>:c<index>", so re-indexing is idempotent and a
  citation can always be traced back to a precise location in a precise paper.
* Chunks that are very short or that look like reference lists / boilerplate are dropped.

Usage:
    python -m src.rag.ingest [--reset]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import time
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import ROOT, settings
from src.rag.embeddings import get_embeddings

MANIFEST = ROOT / "data" / "corpus_manifest.csv"
MIN_CHUNK_CHARS = 200


def load_manifest() -> dict[str, dict[str, str]]:
    with MANIFEST.open() as f:
        return {r["arxiv_id"]: r for r in csv.DictReader(f)}


def clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate line wraps
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def looks_like_references(text: str) -> bool:
    cites = len(re.findall(r"\b(19|20)\d{2}\b", text))
    brackets = len(re.findall(r"\[\d+\]", text))
    arxiv = text.lower().count("arxiv preprint") + text.lower().count("in proceedings of")
    return (cites >= 8 and (brackets >= 4 or arxiv >= 2)) or arxiv >= 3


def load_pages(pdf: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(pdf))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            pages.append((i, clean(page.extract_text() or "")))
        except Exception as exc:  # noqa: BLE001 - a bad page must not abort ingestion
            print(f"  ! {pdf.name} page {i}: {exc!r}")
    return pages


def build_chunks() -> tuple[list[Document], dict[str, dict[str, int]]]:
    manifest = load_manifest()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    docs: list[Document] = []
    stats: dict[str, dict[str, int]] = {}
    pdfs = sorted(Path(settings.corpus_dir).glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs in {settings.corpus_dir}. Run scripts/download_corpus.py first.")
    for pdf in pdfs:
        aid = pdf.stem
        meta = manifest.get(aid)
        if meta is None:
            print(f"skip {pdf.name}: not in manifest")
            continue
        pages = load_pages(pdf)
        n_chunks = 0
        for page_no, text in pages:
            for idx, piece in enumerate(splitter.split_text(text)):
                if len(piece) < MIN_CHUNK_CHARS or looks_like_references(piece):
                    continue
                docs.append(
                    Document(
                        page_content=piece,
                        metadata={
                            "chunk_id": f"{aid}:p{page_no}:c{idx}",
                            "arxiv_id": aid,
                            "title": meta["title"],
                            "topic": meta["topic"],
                            "page": page_no,
                        },
                    )
                )
                n_chunks += 1
        stats[aid] = {"pages": len(pages), "chunks": n_chunks}
        print(f"{aid}: {len(pages)} pages -> {n_chunks} chunks  ({meta['title'][:60]})")
    return docs, stats


def write_sqlite(stats: dict[str, dict[str, int]]) -> None:
    """Structured metadata store used by the Data Agent."""
    manifest = load_manifest()
    Path(settings.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(settings.sqlite_path)
    con.executescript(
        """
        DROP TABLE IF EXISTS papers;
        CREATE TABLE papers (
            arxiv_id TEXT PRIMARY KEY,
            title    TEXT NOT NULL,
            topic    TEXT NOT NULL,   -- rag | retrieval | agents | multi-agent | tools | reasoning | evaluation | foundation
            year     INTEGER NOT NULL,
            month    INTEGER NOT NULL,
            pages    INTEGER,
            chunks   INTEGER          -- number of chunks indexed in the vector store
        );
        """
    )
    for aid, m in manifest.items():
        yy, mm = int(aid[:2]), int(aid[2:4])
        s = stats.get(aid, {})
        con.execute(
            "INSERT INTO papers VALUES (?,?,?,?,?,?,?)",
            (aid, m["title"], m["topic"], 2000 + yy, mm, s.get("pages"), s.get("chunks")),
        )
    con.commit()
    con.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="drop and rebuild the collection")
    args = parser.parse_args()

    t0 = time.time()
    docs, stats = build_chunks()
    print(f"\n{len(docs)} chunks from {len(stats)} papers. Embedding with {settings.embedding_model} ...")

    store = Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )
    if args.reset:
        store.delete_collection()
        store = Chroma(
            collection_name=settings.chroma_collection,
            embedding_function=get_embeddings(),
            persist_directory=settings.chroma_persist_dir,
            collection_metadata={"hnsw:space": "cosine"},
        )
    batch = 128
    for i in range(0, len(docs), batch):
        part = docs[i : i + batch]
        store.add_documents(part, ids=[d.metadata["chunk_id"] for d in part])  # upsert-by-id
        print(f"  indexed {min(i + batch, len(docs))}/{len(docs)}")

    write_sqlite(stats)
    log = {
        "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "papers": len(stats),
        "chunks": len(docs),
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "seconds": round(time.time() - t0, 1),
    }
    Path(settings.chroma_persist_dir, "ingest_log.json").write_text(json.dumps(log, indent=2))
    print("\nDone:", log)


if __name__ == "__main__":
    main()
