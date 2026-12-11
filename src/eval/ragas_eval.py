"""RAGAS evaluation (faithfulness, answer relevancy, context precision, context recall) + latency/cost.

Modes
-----
pipeline  Run the explicit retrieve->augment->generate pipeline in-process (default; no server needed).
endpoint  POST each question to a running /api/chat (e.g. the Cloud Run URL), parse the SSE stream, and
          recover the retrieved chunk texts from the local Chroma index using chunk ids from the trace.
          This measures the *deployed multi-agent system*, including TTFT as seen by a client.

Usage
-----
    python -m src.eval.ragas_eval --mode pipeline
    python -m src.eval.ragas_eval --mode endpoint --url https://<service>.run.app --label warm
Outputs: docs/eval_results/<mode>[-label].json  (per-question rows + aggregate metrics)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
import types
from pathlib import Path

import httpx

from src.config import ROOT, settings
from src.context import TurnContext, set_context

TESTSET = Path(__file__).with_name("testset.json")
OUT_DIR = ROOT / "docs" / "eval_results"


def _import_ragas():
    # ragas 0.4.x imports a module that langchain-community >= 0.4 removed; the symbol is unused by us.
    name = "langchain_community.chat_models.vertexai"
    if name not in sys.modules:
        try:
            __import__(name)
        except ModuleNotFoundError:
            m = types.ModuleType(name)
            m.ChatVertexAI = type("ChatVertexAI", (), {})
            sys.modules[name] = m
    import ragas
    return ragas


async def run_pipeline(questions: list[dict], k: int) -> list[dict]:
    from src.rag.pipeline import answer_with_rag

    rows = []
    for i, item in enumerate(questions, 1):
        ctx = TurnContext()
        set_context(ctx)
        try:
            r = await answer_with_rag(item["question"], k)
            rows.append({**item, "response": r.answer, "contexts": r.contexts, "chunk_ids": r.chunk_ids,
                         "model": r.model, "retrieval_ms": r.retrieval_ms, "llm_ms": r.llm_ms,
                         "ttft_ms": r.ttft_ms, "total_ms": r.total_ms, "cost_usd": r.cost_usd})
            print(f"[{i}/{len(questions)}] {item['id']} {r.model} ttft={r.ttft_ms:.0f}ms total={r.total_ms:.0f}ms", flush=True)
            # Gemini free tier allows 15 requests/minute per model.
            await asyncio.sleep(4)
        except Exception as exc:  # noqa: BLE001
            print(f"[{i}/{len(questions)}] {item['id']} FAILED: {exc}")
    return rows


async def run_endpoint(questions: list[dict], url: str) -> list[dict]:
    from src.rag.retriever import get_store

    store = get_store()
    rows = []
    async with httpx.AsyncClient(timeout=300) as client:
        for i, item in enumerate(questions, 1):
            t0 = time.perf_counter()
            ttft = None
            answer, chunk_ids, done, routes = "", [], {}, []
            try:
                async with client.stream("POST", f"{url.rstrip('/')}/api/chat", json={"query": item["question"]}) as resp:
                    resp.raise_for_status()
                    event = None
                    async for line in resp.aiter_lines():
                        if line.startswith("event:"):
                            event = line[6:].strip()
                        elif line.startswith("data:") and event:
                            d = json.loads(line[5:])
                            if event == "token":
                                if ttft is None:
                                    ttft = (time.perf_counter() - t0) * 1000
                                answer += d["text"]
                            elif event == "reset":
                                answer = ""
                            elif event == "trace" and d.get("kind") == "rag_retrieval":
                                chunk_ids += [h["chunk_id"] for h in d.get("hits", [])]
                            elif event == "trace" and d.get("kind") == "llm_route" and d.get("provider"):
                                routes.append(f"{d['agent']}->{d['provider']}")
                            elif event == "done":
                                done = d
            except Exception as exc:  # noqa: BLE001
                print(f"[{i}/{len(questions)}] {item['id']} FAILED: {exc}")
                continue
            chunk_ids = list(dict.fromkeys(chunk_ids))
            got = store.get(ids=chunk_ids, include=["documents"]) if chunk_ids else {"documents": []}
            rows.append({**item, "response": answer, "contexts": got["documents"], "chunk_ids": chunk_ids,
                         "model": ",".join(routes), "retrieval_ms": done.get("retrieval_ms"),
                         "llm_ms": done.get("llm_ms"), "ttft_ms": ttft,
                         "total_ms": (time.perf_counter() - t0) * 1000, "cost_usd": done.get("est_cost_usd")})
            print(f"[{i}/{len(questions)}] {item['id']} ttft={ttft and round(ttft)}ms total={rows[-1]['total_ms']:.0f}ms", flush=True)
            await asyncio.sleep(4)
    return rows


def judge_llm():
    """Judge = Gemini by default (free tier); falls back to NVIDIA. Override with EVAL_JUDGE=gemini|nvidia."""
    pref = os.getenv("EVAL_JUDGE", "gemini" if settings.google_api_key else "nvidia")
    if pref == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        # Flash-Lite stays inside the free-tier rate limit more reliably than Flash,
        # and Gemini 3.5 Flash-Lite rejects a custom temperature.
        return ChatGoogleGenerativeAI(model=settings.gemini_lite_model, google_api_key=settings.google_api_key,
                                      max_retries=6), f"gemini:{settings.gemini_lite_model}"
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=settings.nvidia_model, api_key=settings.nvidia_api_key,
                      base_url=settings.nvidia_base_url, temperature=0.0, max_retries=4), f"nvidia:{settings.nvidia_model}"


def score(rows: list[dict]) -> dict:
    _import_ragas()
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy
    from ragas.run_config import RunConfig

    from src.rag.embeddings import get_embeddings

    llm, judge_name = judge_llm()
    ds = EvaluationDataset.from_list([
        {"user_input": r["question"], "retrieved_contexts": r["contexts"] or [""], "response": r["response"],
         "reference": r["reference"]} for r in rows])
    result = evaluate(
        ds,
        metrics=[Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithReference(), LLMContextRecall()],
        # Gemini rejects n>1 ("Multiple candidates is not enabled"). bypass_n batches
        # repeated prompts instead of setting candidate_count.
        llm=LangchainLLMWrapper(llm, bypass_n=True),
        embeddings=LangchainEmbeddingsWrapper(get_embeddings()),
        run_config=RunConfig(timeout=300, max_retries=8, max_workers=1),
        raise_exceptions=False,
    )
    df = result.to_pandas()
    # RAGAS 0.4 names the reference-based precision metric differently from the report.
    rename = {
        "llm_context_precision_with_reference": "context_precision",
        "llm_context_recall": "context_recall",
    }
    df = df.rename(columns=rename)
    metric_cols = [c for c in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
                   if c in df.columns]
    for r, (_, row) in zip(rows, df.iterrows()):
        for c in metric_cols:
            v = row[c]
            r[c] = None if v != v else float(v)  # NaN -> None
    agg = {}
    for c in metric_cols:
        vals = [v for v in df[c] if v == v]
        agg[c] = round(float(sum(vals) / len(vals)), 4) if vals else None
    return {"judge": judge_name, "metrics": agg}


def pct(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


def latency_summary(rows: list[dict]) -> dict:
    out = {}
    for key in ("retrieval_ms", "llm_ms", "ttft_ms", "total_ms", "cost_usd"):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if vals:
            out[key] = {"mean": round(statistics.mean(vals), 4), "median": round(statistics.median(vals), 4),
                        "p95": round(pct(vals, 95), 4), "n": len(vals)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pipeline", "endpoint"], default="pipeline")
    ap.add_argument("--url", help="base URL for endpoint mode")
    ap.add_argument("--label", default="", help="suffix for the output file, e.g. warm / cold")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k", type=int, default=settings.rag_top_k)
    ap.add_argument("--skip-ragas", action="store_true", help="latency/cost only")
    args = ap.parse_args()

    questions = json.loads(TESTSET.read_text())
    if args.limit:
        questions = questions[: args.limit]
    rows = asyncio.run(run_pipeline(questions, args.k) if args.mode == "pipeline"
                       else run_endpoint(questions, args.url or ""))
    report: dict = {"mode": args.mode, "k": args.k, "n_questions": len(questions), "n_answered": len(rows),
                    "latency": latency_summary(rows)}
    if rows and not args.skip_ragas:
        report |= score(rows)
    report["rows"] = rows
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.mode}{'-' + args.label if args.label else ''}.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
