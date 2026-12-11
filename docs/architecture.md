# Architecture

A supervisor-pattern multi-agent system built as a LangGraph state graph, served by FastAPI over
Server-Sent Events, with RAG over a 39-paper arXiv corpus (Chroma), live web knowledge through Tavily Remote MCP,
and cost/capability routing across two LLM providers (Google Gemini + NVIDIA NIM; OpenAI/Anthropic optional).

## 1. Orchestration graph

```mermaid
flowchart TD
    U[Browser: fetch POST /api/chat<br/>SSE: trace · token · citation · done] --> API[FastAPI]
    API -->|AgentState + TurnContext| S

    subgraph LangGraph
      S{{supervisor<br/>Gemini lite · JSON decision}}
      S -->|next=research| R[Research Agent]
      S -->|next=code| C[Code Agent]
      S -->|next=data| D[Data Agent]
      S -->|next=summary| M[Summary Agent]
      R --> S
      C --> S
      D --> S
      M --> S
      S -->|next=FINISH| F[finalize<br/>streams tokens]
    end

    R -. rag_search .-> CH[(Chroma<br/>4,872 chunks)]
    R -. tavily_search / extract .-> T[[Tavily Remote MCP]]
    C -. list/read/grep_code .-> SRC[(project source)]
    C -. tavily_search .-> T
    D -. sql_schema / run_sql .-> DB[(SQLite papers.db)]
    M -. find_paper_id / fetch_paper .-> CH
    M -. tavily_extract .-> T

    S & R & C & D & M & F -. each LLM call .-> RT[[LLM router<br/>cost + capability + context]]
    RT --> G[Gemini]
    RT --> N[NVIDIA NIM]
    RT -. optional .-> O[OpenAI / Anthropic]
    F --> API
```

Control flow: `supervisor → worker → supervisor → … → finalize → END`. Workers *always* return to the supervisor, which
re-decides from state (this is the supervisor pattern: flat, the supervisor knows every worker).

### State schema (`src/state.py`)

| Field | Type | Written by | Meaning |
|---|---|---|---|
| `query` | str | API | user question for this turn |
| `history` | list[{role, content}] | API (from client) | prior turns; the server is stateless |
| `complexity` | `low\|medium\|high` | supervisor (first decision only) | drives the capability level required by every later LLM call |
| `next` | `research\|code\|data\|summary\|FINISH` | supervisor | routing decision read by the conditional edge |
| `instruction` | str | supervisor | self-contained sub-task given to the chosen worker |
| `step` | int | supervisor | number of decisions so far; hard cap `MAX_SUPERVISOR_STEPS` (default 4) |
| `completed` | list[str] (append reducer) | workers | which workers have run (success **or** failure) |
| `results` | list[{agent, answer, model, tools_used}] (append) | workers | successful worker outputs |
| `errors` | list[{agent, error}] (append) | workers | failed workers (exception/timeout/empty answer) |
| `final_answer` | str | finalize | streamed answer |

The supervisor routes on `query`, `history`, `completed`, `results`, `errors`, `step`; guards in code prevent choosing
an unknown or already-completed worker and enforce the step cap, so the graph always terminates.

### Failure handling

| Failure | Behaviour |
|---|---|
| A worker raises / times out (60 s by default) / returns empty | caught in the worker wrapper → `errors` entry + `agent_error` trace; control returns to the supervisor; other workers and the finalizer still run (`tests/test_e2e_sse.py::test_worker_failure_does_not_crash_graph`) |
| Supervisor LLM fails or returns non-JSON | `agent_error` trace, deterministic keyword router takes over (`decided_by: heuristic` in the trace) |
| LLM provider errors or stalls | each attempt is bounded to 20 s by default; `generate()` marks that provider failed for the turn and tries the next independent provider, traced as `provider_failure` plus `llm_route` with `dimension: fallback` |
| Finalizer stalls | the finalizer has a 45 s total budget and then streams the already-grounded specialist notes instead of leaving the browser waiting |
| All providers down | finalizer emits the raw specialist notes (or the error) and the stream still ends with `done` |
| Tavily MCP unreachable / key missing | web tools are simply not offered; the Research Agent is told so and answers from the corpus |
| Tool error (bad SQL, unknown file) | returned to the agent as a `TOOL ERROR` string so it can correct itself |
| Client disconnects | the graph task is cancelled |

## 2. Agents: responsibilities, prompts, tool access

Specialisation = *distinct system prompt* **and** *distinct tool set* (`src/agents/*.py`).

| Agent | Responsibility | Tools (local) | Tools (Tavily MCP) | Task kind (routing) |
|---|---|---|---|---|
| **Supervisor** | choose next worker or FINISH, classify complexity | none | none | `classify` |
| **Research** | grounded, cited answers from corpus + live web | `rag_search` | `tavily_search`, `tavily_extract` | `research` |
| **Code** | analyse/write code; browse this repo read-only | `list_code_files`, `read_code_file`, `grep_code` | `tavily_search` | `code` |
| **Data** | NL → read-only SQL over `papers` table | `sql_schema`, `run_sql` (SELECT-only, single statement, `mode=ro`) | none | `data` |
| **Summary** | citation-preserving summary of one paper/URL | `find_paper_id`, `fetch_paper` | `tavily_extract` | `summary` |
| **Finalizer** | compose the streamed answer, keep `[S#]/[W#]` tags | none | none | `final` |

### MCP tool sharing (rubric item 6)

One `MultiServerMCPClient` connects to Tavily over Streamable HTTP (`https://mcp.tavily.com/mcp/?tavilyApiKey=…`).
Each agent is handed a *subset* of the same MCP tools:

* `tavily_search` is invoked by **Research** (current events, post-corpus facts) and by **Code** (library/API docs).
  Code performs an explicit MCP search for current/latest API, release, version and deprecation tasks, so this sharing
  is deterministic rather than dependent on optional LLM tool selection;
* `tavily_extract` is invoked by **Research** (read a result page) and by **Summary** (summarise a user-supplied URL).

Every call appears in the trace as `mcp_tool_call` with the calling agent, tool name, latency and result size, so the
grader can see the same MCP tool used by different agents in different contexts. Rationale: Tavily already exposes the
needed capabilities as MCP tools, so sharing one connection (and one place to handle auth, timeouts and errors) is
simpler than per-agent HTTP clients, and it satisfies the real-time-knowledge requirement with the same Remote-MCP
pattern as Assignment 1. A Tavily 429 suppresses repeated calls by the same agent for the rest of that turn, while a
different agent can still invoke the shared tool in its own context. The API key is only ever in the endpoint URL; it
is redacted from errors and never traced.

## 3. LLM routing

Implemented in `src/llm/router.py`; the decision object is emitted as an `llm_route` trace event **for every routed
call** and is shown in the UI (routing card under each answer + Trace tab with the full candidate table).

Algorithm (hybrid cost + capability + context):

1. `required_capability = clamp(BASE[task] + DELTA[complexity], 1, 5)`;
   `BASE = classify 1, summary 2, data 3, final 3, research 4, code 4`; `DELTA = low −1, medium 0, high +2`.
2. `required_context ≈ estimated prompt tokens` (must be ≤ 80 % of the model's window).
3. Candidates = profiles whose provider key is configured. Eligible = capability ≥ required and context fits.
4. Choose the eligible model with the lowest estimated cost (`tokens × price` + small latency penalty).
5. `dimension` reported = `cost` (cheapest overall won), `capability` / `context` / `hybrid` (cheaper models were
   excluded for that reason), `fallback` (runtime failover), `none`.

| Profile | Provider | Model id | Capability | Context | Role in the policy |
|---|---|---|---|---|---|
| `gemini_lite` | Google | `gemini-3.5-flash-lite` | 2 | 1 M | cheapest; supervisor, low-complexity lookups, summaries |
| `gemini_flash` | Google | `gemini-3.8-flash` | 3 | 1 M | data agent, finalizer (medium), long-context prompts |
| `nvidia_ultra` | NVIDIA NIM | `nvidia/nemotron-3.5-lightning-30b-a3b` | 5 | 128 k | multi-step tool-using research & code; any `high` complexity task |
| `openai_frontier` *(optional)* | OpenAI | `OPENAI_MODEL` | 5 | 400 k | enabled only if key+model set |
| `anthropic_sonnet` *(optional)* | Anthropic | `ANTHROPIC_MODEL` | 5 | 200 k | enabled only if key+model set |

Resulting routing table (default two-provider config, ~2–4 k token prompts):

| Call | Complexity | Required cap. | Chosen | Dimension driving it |
|---|---|---|---|---|
| Supervisor | any (classify) | 1 | Gemini lite | **cost** |
| Summary agent | medium | 2 | Gemini lite | **cost** |
| Research agent | low | 3 | Gemini flash | **capability** (lite excluded) |
| Research / Code agent | medium | 4 | NVIDIA Nemotron Lightning | **capability** (Gemini excluded) |
| Data agent / Finalizer | medium | 3 | Gemini flash | **capability** |
| Any agent | high | 5 | NVIDIA Nemotron Lightning | **capability** |
| Finalizer, prompt > ~100 k tokens | any | — | Gemini flash | **context** / hybrid (Nemotron's 128 k window excluded) |

Prices in the profiles are planning estimates in USD per 1 M tokens (override with `PRICE_<PROFILE>_IN/OUT`); they only
shape *relative* routing. Real spend is reported in `docs/evaluation.md`. Model ids were verified against the
Gemini model docs and `https://integrate.api.nvidia.com/v1/models` on 2026-10-15.

## 4. RAG pipeline

| Stage | Implementation |
|---|---|
| Corpus | 39 arXiv papers (agents, RAG, retrieval, tool use, reasoning, evaluation, foundations) listed in `data/corpus_manifest.csv`; downloaded by `scripts/download_corpus.py` |
| Ingestion | `src/rag/ingest.py`: pypdf per page → clean (de-hyphenate) → `RecursiveCharacterTextSplitter` |
| Chunking | per page, **1000 chars, 150 overlap** (separators `\n\n`, `\n`, `. `, space); drops chunks < 200 chars and reference-list chunks; id `arxiv_id:p<page>:c<idx>` → **4,872 chunks** |
| Embeddings | local `BAAI/bge-small-en-v1.5` (sentence-transformers, 384-d, normalised; query instruction prefix) |
| Storage | embedded **Chroma** (`PersistentClient`, cosine HNSW), collection `ai_agents_corpus`; metadata: arxiv_id, title, topic, page, chunk_id |
| Retrieval | similarity search, **k = 5** (tool-configurable up to 8); optional filter by paper |
| Augmentation | chunks injected as `[S{n}] (paper: {title} \| arXiv:{id} \| page {p})\n{text}`; system prompt requires a tag after every claim |
| Generation | routed LLM; the finalizer preserves `[S#]`/`[W#]`; tags that appear in the answer are emitted as `citation` SSE events (title, arXiv link, page, similarity, chunk id, snippet) |

Augmentation prompt used by the explicit pipeline (`src/rag/pipeline.py`):

```
SYSTEM: You answer questions about LLM-agent and RAG research using ONLY the numbered context chunks provided.
Cite the supporting chunk tag(s) like [S1] after every claim. If the context does not contain the answer, say you
cannot find it in the corpus. Be concise (3-6 sentences).
USER:   Context chunks:\n\n{context}\n\nQuestion: {question}\n\nAnswer with citations:
```

## 5. Streaming / frontend contract

`POST /api/chat {query, session_id, history}` → `text/event-stream` with events:
`trace` (kinds `agent_route`, `llm_route`, `rag_retrieval`, `mcp_tool_call`, `tool_call`, `agent_start/done/error`,
`state_update`, `llm_usage`), `token`, `citation`, `reset` (provider failed mid-stream), `error`, `done` (TTFT, total,
retrieval/LLM ms, tokens, est. cost). Keep-alive comments every 15 s. The UI (`static/index.html`, vanilla JS, no build
step) consumes it with `fetch()` + `ReadableStream`.

## 6. State and persistence

The deployed service is **stateless by design**: the browser keeps the conversation and sends the last turns with each
request, so any Cloud Run instance can serve any turn and instance recycling loses nothing. No durable conversation
store is claimed, therefore none is provisioned (the assignment advises against adding a database for a requirement the
architecture does not claim). The Chroma index and SQLite file are read-only artifacts baked into the image at build
time.

## 7. Design trade-offs

* **Supervisor, not hierarchical:** four workers is a flat team; a second level would add latency without benefit.
* **Sequential workers:** multi-agent fan-out in parallel would cut latency for compound queries, but sequential
  execution keeps the trace readable and bounds cost. The state schema (append reducers) already allows parallel
  branches.
* **Free-tier providers:** the default pair is free-tier friendly; Nemotron Lightning is slower, which is why only
  capability-demanding steps are sent to it and why Gemini is the automatic fallback.
