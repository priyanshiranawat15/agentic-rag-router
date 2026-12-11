# Agentic RAG Router

A supervisor-orchestrated multi-agent RAG system with intelligent model routing. Built with LangGraph, it combines
RAG over 39 arXiv papers on LLM agents (Chroma),
live web knowledge through Tavily Remote MCP, cost/capability routing across two LLM providers (Gemini + NVIDIA NIM),
a FastAPI SSE backend and a vanilla HTML/JS chat UI with routing decisions, an inspectable trace log and linked
citations. Deployed on Google Cloud Run.

Originally developed as a CSCI 599 project.

## Live demo

Try the deployed application: **[Open Agentic RAG Router](https://multi-agent-rag-ubxbemmgia-uw.a.run.app/)**

The service runs on Google Cloud Run. Initial responses may take longer if the instance or model provider is cold.

* Architecture, state schema, routing table, RAG design: [`docs/architecture.md`](docs/architecture.md)
* Evaluation (RAGAS, latency, cost): [`docs/evaluation.md`](docs/evaluation.md)
* Process log: [`PROCESS_LOG.md`](PROCESS_LOG.md)

## What it does

| Query type (example) | Path |
|---|---|
| "How does Self-RAG decide when to retrieve?" | supervisor → **Research** (RAG over the corpus) → finalizer, cited `[S#]` |
| "What's the latest news about LangGraph?" | supervisor → **Research** (Tavily MCP web search) → finalizer, cited `[W#]` |
| "Summarize the ReAct paper." | supervisor → **Summary** (`fetch_paper`) → finalizer |
| "How many papers per topic are in the corpus?" | supervisor → **Data** (read-only SQL over SQLite) → finalizer |
| "Explain how the router in this codebase works." | supervisor → **Code** (reads the repo) → finalizer |
| "Use current LangGraph docs to write a Command API example." | supervisor → **Code** (Tavily MCP + repo tools) → finalizer |
| "hi" | supervisor → FINISH → finalizer |

Frontend: left = chat (streams tokens) + per-turn **routing card** (which agent, which LLM provider, why);
right = **Trace** (agent routes, LLM routes with full candidate table, RAG retrievals, MCP tool calls, state updates,
token/cost usage), **Citations** (arXiv links, page, similarity, chunk id, snippet; click `[S1]` in the answer to jump),
**Models** (routing table).

## Requirements and cost / access

| Need | Where | Cost |
|---|---|---|
| Python 3.13 | python.org / pyenv | free |
| Google Gemini API key | https://aistudio.google.com/apikey | free tier (rate-limited) |
| NVIDIA NIM API key | https://build.nvidia.com | free developer credits / rate limit |
| Tavily API key | https://tavily.com (claim the CSCI 599 student plan) | free student plan |
| gcloud CLI + GCP project with billing | cloud.google.com | USC credit covers Cloud Run |
| *(optional)* OpenAI / Anthropic keys | platform.openai.com / console.anthropic.com | pay-as-you-go; a ChatGPT/Codex subscription is **not** an API key |

You need **at least two different LLM providers**' keys for routing to be meaningful (the router only uses providers
whose key is set; with one provider it still works but the two-provider requirement is not demonstrated).
Embeddings are local (no key). Prices and free tiers change — verify on each provider's page. Model ids were verified
2026-10-15 and are env-configurable in `.env`.

## Local development

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # exact pins; includes torch, RAGAS, pytest
cp .env.example .env                       # then fill in GOOGLE_API_KEY, NVIDIA_API_KEY, TAVILY_API_KEY

python scripts/download_corpus.py          # 39 arXiv PDFs -> data/corpus/ (~1 min)
python -m src.rag.ingest --reset           # chunk + embed + index -> chroma_index/ + data/papers.db (~10 min CPU)

uvicorn main:app --reload --port 8000      # open http://localhost:8000
```

No keys yet? `python scripts/demo_server_fake_llm.py` runs the whole stack (real retrieval, graph, routing, SSE, UI)
with canned LLM answers, so you can try the interface.

Tests (no keys needed; they use fake LLMs and the real index): `python -m pytest -q`
(router policy, SQL guard, Tavily citation tagging, end-to-end SSE, worker failure, provider failover).

Evaluation: see `docs/evaluation.md` (`python -m src.eval.retrieval_check`, `python -m src.eval.ragas_eval`).

## Deploy to Cloud Run

```bash
gcloud auth login
cp .env.example .env                       # fill keys + GCP_PROJECT_ID (+ GCP_REGION, CLOUD_RUN_SERVICE)
./deploy.sh
```

`deploy.sh` does the following (run the commands yourself if you prefer):

1. `gcloud services enable run cloudbuild artifactregistry secretmanager`
2. `gcloud builds submit --tag <image> --timeout=3600 --machine-type=e2-highcpu-8 .` — the Dockerfile installs CPU-only
   torch, bakes the embedding model, downloads the corpus and **builds the Chroma index inside the image**
   (multi-stage, Python 3.13-slim, non-root user, binds `$PORT`).
3. Stores `GOOGLE_API_KEY`, `NVIDIA_API_KEY`, `TAVILY_API_KEY` in **Secret Manager** and mounts them as env vars (keys
   are never in the image or the repo).
4. `gcloud run deploy … --allow-unauthenticated --memory 2Gi --cpu 2 --cpu-boost --concurrency 4 --timeout 300
   --min-instances 1 --max-instances 3`.

Memory is 2 Gi (not 1 Gi): PyTorch + the embedding model + Chroma need ≈ 1 GB resident. The service starts loading the
model and MCP tools before accepting traffic. One minimum instance avoids grading/demo cold starts; set
`--min-instances 0` after grading if avoiding idle-instance cost matters more than first-turn latency.

### Verify after deploy

```bash
URL=$(gcloud run services describe multi-agent-rag --region us-west1 --format='value(status.url)')
curl -s $URL/api/health       # status ok, indexed_chunks 4872, providers [gemini,nvidia], tavily_tools [...]
```

Then in the browser: (1) a corpus question → trace shows `rag_retrieval`, `[S#]` citations; (2) "latest news about …"
→ `mcp_tool_call` to Tavily and `[W#]` citations; (3) the `llm_route` events show provider and the reason.

## Project layout

```
main.py                     uvicorn entrypoint (main:app)
src/app.py                  FastAPI: /api/chat (SSE), /api/health, /api/models, static frontend
src/graph.py                LangGraph supervisor + workers + finalizer
src/state.py                AgentState schema
src/agents/                 research, code, data, summary (each: own prompt + own tools)
src/llm/router.py           cost/capability/context routing, fallback, usage accounting
src/tools/                  local tools (RAG, SQL, code browse) + Tavily MCP client
src/rag/                    embeddings, ingest, retriever, explicit RAG pipeline
src/eval/                   RAGAS + retrieval checks, 24-question test set
static/index.html           vanilla HTML/CSS/JS UI (no build step, no node_modules)
data/corpus_manifest.csv    the 39-paper corpus definition
tests/                      pytest suite with fake LLMs
```

## Design notes / limitations

* The server is **stateless**; the browser sends conversation history each turn. No durable store is claimed.
* Workers run sequentially; the supervisor is capped at 4 decisions per turn.
* Cost numbers use the rates dated in `docs/evaluation.md`. The NVIDIA trial endpoint bills $0; a planning rate above Gemini Flash keeps cheap tasks on Gemini.
* Each provider attempt is limited to 20 seconds, workers to 60 seconds, and the finalizer to 45 seconds. If Gemini is unavailable or slow, the router records a `provider_failure` event and tries NVIDIA instead of leaving the stream unfinished.
* The deployed service keeps one warm instance for grading reliability. Representative post-deployment turns completed in 35-46 seconds; provider availability still affects TTFT because the graph makes several real LLM and tool calls.
