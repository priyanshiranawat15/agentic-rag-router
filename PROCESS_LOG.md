# Process Log

## AI tools used
Cursor's agent and Codex helped write, test, and revise the code and documentation. I chose the providers, corpus, and routing policy. The deployed models are Gemini 3.8 Flash, Gemini 3.5 Flash-Lite, and NVIDIA NIM `nvidia/nemotron-3.5-lightning-30b-a3b`. Embeddings use local `BAAI/bge-small-en-v1.5`. I verified the model identifiers against the provider catalogs.

## Development narrative
The corpus contains 39 arXiv papers split by page into 1,000-character chunks with 150-character overlap. After removing short and reference-list chunks, the Chroma index contains 4,872 chunks. My first router favored Gemini too heavily, so I changed it to consider cost, capability, context size, and task complexity. I also added bounded provider, worker, and finalizer timeouts after deployed requests exposed long stalls.

## Verification narrative
Twenty-two pytest cases pass, covering routing, SQL safety, worker failure, provider timeout and failover, SSE, and MCP sharing. Retrieval scored hit@5 = 1.0 and MRR 0.979 on 24 fixed questions. The NVIDIA RAG pipeline scored 0.866 faithfulness, 0.874 answer relevance, 0.455 context precision, and 0.438 context recall. After the reliability changes, live Cloud Run tests completed in 35-46 seconds, including RAG citations, arbitrary web retrieval, Gemini-to-NVIDIA fallback, and Tavily calls attributed separately to Research and Code.

## What I learned
Free-tier availability and model latency affected the system as much as graph correctness. Application-level deadlines were necessary because SDK timeouts alone did not reliably bound requests. I also learned that tool access does not prove tool sharing: deployed traces must show different agents actually invoking the same MCP tool. One Tavily connection with agent-attributed traces made that behavior inspectable.
