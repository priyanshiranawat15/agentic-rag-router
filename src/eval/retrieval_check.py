"""LLM-free retrieval sanity metrics over the RAGAS test set: hit@k and MRR of the gold source paper.

    python -m src.eval.retrieval_check
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from src.rag import retriever

TESTSET = Path(__file__).with_name("testset.json")


def main() -> None:
    items = json.loads(TESTSET.read_text())
    retriever.warmup()
    ks = (1, 3, 5)
    hits = {k: 0 for k in ks}
    rr, lat = [], []
    misses = []
    for it in items:
        t = time.perf_counter()
        res = retriever.retrieve(it["question"], k=5)
        lat.append((time.perf_counter() - t) * 1000)
        ranks = [i for i, r in enumerate(res, 1) if r["arxiv_id"] == it["source_arxiv_id"]]
        rank = ranks[0] if ranks else None
        rr.append(1 / rank if rank else 0.0)
        for k in ks:
            hits[k] += bool(rank and rank <= k)
        if not rank:
            misses.append(it["id"])
    n = len(items)
    out = {"n": n, **{f"hit@{k}": round(hits[k] / n, 3) for k in ks}, "mrr": round(sum(rr) / n, 3),
           "mean_retrieval_ms": round(sum(lat) / n, 1), "misses": misses}
    print(json.dumps(out, indent=2))
    Path("docs/eval_results").mkdir(parents=True, exist_ok=True)
    Path("docs/eval_results/retrieval_check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
