# syntax=docker/dockerfile:1
# ---- build stage: dependencies, embedding model, (optional) RAG index ---------------------------------------
FROM python:3.13-slim AS build
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/opt/hf TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /app

COPY requirements.txt .
# CPU-only torch (the default Linux wheel drags in ~3 GB of CUDA libraries Cloud Run cannot use).
RUN pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

# Bake the embedding model into the image so cold starts never hit the HuggingFace Hub.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('${EMBEDDING_MODEL}')"

COPY . .
# Build the RAG index from the arXiv corpus inside the image (reproducible, architecture-independent).
# Slow on small Cloud Build machines: deploy.sh uses e2-highcpu-8. A pre-built index in the build context
# is also honoured (remove chroma_index from .dockerignore to use it).
RUN if [ ! -f chroma_index/ingest_log.json ]; then \
        python scripts/download_corpus.py && python -m src.rag.ingest --reset; \
    fi \
    && rm -rf data/corpus

# ---- runtime stage ----------------------------------------------------------------------------------------------
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PATH=/opt/venv/bin:$PATH HF_HOME=/opt/hf HF_HUB_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false ANONYMIZED_TELEMETRY=False CHROMA_PERSIST_DIR=/app/chroma_index
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/hf /opt/hf
COPY --from=build /app /app
RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser
EXPOSE 8080
# Cloud Run injects PORT (8080 by default).
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080} --timeout-keep-alive 75"]
