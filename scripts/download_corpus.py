"""Download the arXiv PDFs listed in data/corpus_manifest.csv into data/corpus/.

Idempotent: files already present (and non-trivial in size) are skipped.
Usage: python scripts/download_corpus.py
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "corpus_manifest.csv"
OUT = ROOT / "data" / "corpus"
HEADERS = {"User-Agent": "csci599-assignment2-corpus-fetch/1.0 (educational use)"}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(MANIFEST.open()))
    failed: list[str] = []
    with httpx.Client(headers=HEADERS, follow_redirects=True, timeout=60) as client:
        for i, row in enumerate(rows, 1):
            aid = row["arxiv_id"]
            dest = OUT / f"{aid}.pdf"
            if dest.exists() and dest.stat().st_size > 50_000:
                print(f"[{i}/{len(rows)}] {aid} cached")
                continue
            ok = False
            for attempt in range(3):
                try:
                    r = client.get(f"https://arxiv.org/pdf/{aid}")
                    if r.status_code == 200 and r.content[:4] == b"%PDF":
                        dest.write_bytes(r.content)
                        print(f"[{i}/{len(rows)}] {aid} ok ({len(r.content) // 1024} KB)")
                        ok = True
                        break
                    print(f"[{i}/{len(rows)}] {aid} HTTP {r.status_code}, retrying")
                except httpx.HTTPError as exc:
                    print(f"[{i}/{len(rows)}] {aid} error {exc!r}, retrying")
                time.sleep(3 * (attempt + 1))
            if not ok:
                failed.append(aid)
            time.sleep(1.0)  # be polite to arXiv
    if failed:
        print("FAILED:", ", ".join(failed))
        return 1
    print("All papers downloaded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
