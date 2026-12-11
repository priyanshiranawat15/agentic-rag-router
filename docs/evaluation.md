# Evaluation report

> **Status:** RAGAS and retrieval measurements were collected on 2026-10-15/16. The original cold/warm endpoint
> measurements below are preserved as pre-reliability-fix evidence. The service was redeployed on 2026-10-27 with
> one minimum instance plus bounded provider, worker, and finalizer timeouts. Post-deployment verification is reported
> separately below. Token costs are estimates from the configured rates, not an invoice; the free tiers billed $0.

## 1. Test set

`src/eval/testset.json` — 24 fixed questions, each with a hand-written reference answer and the gold source paper
(`source_arxiv_id`), spanning RAG, retrieval, agents, multi-agent, tool use, reasoning, evaluation and foundation
papers in the corpus (39 papers, 4,872 chunks, k = 5). Chunking is per PDF page, 1,000 characters with 150
overlap; chunks shorter than 200 characters and reference-list chunks are dropped (same policy as
`docs/architecture.md`). The reference answers were written from the papers' abstracts and headline claims and are
retained with the raw evaluation rows.

## 2. Retrieval quality without an LLM (measured 2026-10-15)

`python -m src.eval.retrieval_check` — does the gold paper appear in the top-k chunks?

| hit@1 | hit@3 | hit@5 | MRR | mean retrieval latency |
|---|---|---|---|---|
| 0.958 | 1.000 | 1.000 | 0.979 | 17.6 ms (local, warm, CPU) |

## 3. RAGAS

Judge: `gemini-3.5-flash-lite` (RAGAS 0.4.3). Metrics: Faithfulness, ResponseRelevancy with `strictness=1`
(Flash-Lite rejects `n>1` candidate generations), LLMContextPrecisionWithReference, LLMContextRecall.
Raw rows: `docs/eval_results/pipeline-router.json`, `docs/eval_results/pipeline-gemini.json`.

Pipeline mode is the explicit retrieve → augment → generate path, not the supervisor. With both keys set, that path
sends the research step to NVIDIA (`nemotron-3.5-lightning-30b-a3b`, thinking disabled). With `NVIDIA_API_KEY` unset,
all 17 completed answers came back from `gemini-3.5-flash-lite`.

| Metric | NVIDIA pipeline (n = 24) | Gemini pipeline |
|---|---|---|
| Faithfulness | 0.866 (24/24) | 1.000 (11 scored of 17 answered) |
| Answer relevance | 0.874 (24/24) | 0.868 (11/17) |
| Context precision | 0.455 (24/24) | 0.568 (10/17) |
| Context recall | 0.438 (24/24) | 0.682 (11/17) |

Answer relevance for the NVIDIA run was scored on 2026-10-16, after the first judge pass left 23 of 24 rows empty
(Flash-Lite rejects multi-sample calls). The retry used one candidate per question and finished all 24.

The Gemini run answered 17 of 24 questions. The last 7 failed with HTTP 429 (`gemini-3.5-flash-lite` free tier is
15 requests/minute). Of the 17, the judge itself timed out on several rows, so each metric's `n` is the number of
rows that received a score. Faithfulness of 1.0 is that scored subset, not a claim about the 7 dropped questions.

The four required RAGAS metrics are complete for all 24 questions on the explicit retrieve -> augment -> generate
pipeline. Endpoint-mode RAGAS was not repeated because it measures additional supervisor/finalizer behavior rather
than the isolated RAG pipeline evaluated by this assignment criterion.

## 4. Latency

Two different things were timed.

**Local RAG pipeline, warm process, NVIDIA, n = 24.** Median is the number to quote. The mean is higher because a
few NVIDIA calls took 90–145 s on the shared free endpoint. Retrieval mean (1.0 s) is pulled up by the first call,
which loads the embedding model; the median is 64 ms.

| | TTFT | Retrieval | LLM | End-to-end |
|---|---|---|---|---|
| Median | 13.2 s | 64 ms | 23.3 s | 25.5 s |
| p95 | 91.1 s | 600 ms | 127.0 s | 127.0 s |

The same pipeline on Gemini Flash-Lite (17 answered) is much faster: median TTFT 0.88 s, retrieval 33 ms, LLM 0.95 s,
end-to-end 1.2 s. p95 end-to-end 3.8 s.

**Original deployed multi-agent service (pre-fix)**, one question (`q01`, Self-RAG),
`https://multi-agent-rag-ubxbemmgia-uw.a.run.app`. Cold was the first chat after the instance had scaled to zero;
warm was the next chat a few minutes later.
`docs/eval_results/endpoint-cold.json`, `docs/eval_results/endpoint-warm.json`.

| | TTFT | Retrieval | LLM | End-to-end | Est. cost |
|---|---|---|---|---|---|
| Cold (n = 1) | 237.7 s | 376 ms | 96.7 s | 255.8 s | $0.012 |
| Warm (n = 1) | 62.0 s | 305 ms | 76.1 s | 78.4 s | $0.024 |

Most of the cold gap is container start plus embedding-model load before the first token. Retrieval itself stays
under half a second once the index is open. The warm turn is still about a minute because the supervisor, the
research model, and the finalizer each make a real call, and Gemini Flash was already out of daily quota so the
finalizer had to fail over.

**Post-fix deployed verification (2026-10-27, revision `multi-agent-rag-00002-ztl`, min instances = 1).** These are
targeted grading checks rather than a statistical benchmark. Health returned HTTP 200 in 0.09 s. A Code-agent current
documentation task invoked Tavily and completed in 38.7 s (TTFT 32.1 s). A current-events Research task invoked the
same Tavily search tool and completed in 38.5 s (TTFT 35.0 s). A Self-RAG corpus query emitted linked chunk citations
and completed in 46.2 s (TTFT 43.4 s, retrieval 316 ms). The grading guide's arbitrary Ecuador query returned HTTP
200 in 40.4 s. Gemini failures/timeouts were traced and recovered through NVIDIA within the request budget.

## 5. Cost per query

Rates checked 2026-10-15 against [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing). Estimates use
`usage` token counts times these rates. The NVIDIA build.nvidia.com trial does not publish a token price and billed
$0; the planning rate sits just above Gemini Flash so a task both models can do still prefers Gemini.

| Model | Input / 1M | Output / 1M | What was billed |
|---|---|---|---|
| `gemini-3.5-flash-lite` (Standard) | $0.30 | $2.50 | $0 (free tier, 15 RPM) |
| `gemini-3.8-flash` (intro rate through 2026-12-31) | $0.75 | $3.75 | $0 (free tier, 20 requests/day; cap was hit) |
| `nemotron-3.5-lightning-30b-a3b` | $0.80 planning | $4.00 planning | $0 (NVIDIA trial endpoint) |

| Item | Value |
|---|---|
| Mean estimated LLM cost / query, NVIDIA pipeline (n = 24) | $0.0015 |
| Mean estimated LLM cost / query, Gemini pipeline (n = 17) | $0.0007 |
| One warm multi-agent turn on Cloud Run | $0.024 |
| Embedding cost (ingestion) | $0 — local `bge-small-en-v1.5` |
| Tavily | not called by these corpus questions |
| Amount actually billed for LLM calls | $0 |
| Cloud Run | current revision built in Cloud Build in 16 min 22 s on `e2-highcpu-8`; service `multi-agent-rag` in `us-west1` (2 GiB, 2 CPU, min instances 1, max 3, concurrency 4). Charged to the open Education billing account. The invoice was not pulled. |

## 6. Provider comparison

Same 24 questions, same retriever, k = 5. NVIDIA is the default research route. Gemini is the run with
`NVIDIA_API_KEY` unset. Gemini is faster and cheaper per call and scored higher on the rows the judge finished,
on a smaller sample. NVIDIA answered every question. Neither number is the full multi-agent system.

| | NVIDIA Lightning (n = 24) | Gemini Flash-Lite (n = 17 answered) |
|---|---|---|
| Median end-to-end | 25.5 s | 1.2 s |
| p95 end-to-end | 127 s | 3.8 s |
| Mean estimated cost | $0.0015 | $0.0007 |
| Faithfulness | 0.866 | 1.000 (11 scored) |
| Answer relevance | 0.874 | 0.868 (11 scored) |
| Context precision | 0.455 | 0.568 (10 scored) |
| Context recall | 0.438 | 0.682 (11 scored) |

Thinking is turned off for the NVIDIA model (`enable_thinking: false`). With it on, one short RAG answer took about
3.5 minutes before the first token, which is past Cloud Run's 300 s request limit.
