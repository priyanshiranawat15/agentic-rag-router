"""Local sentence-transformers embeddings (no API key, no external service)."""
from __future__ import annotations

from functools import lru_cache

from langchain_core.embeddings import Embeddings

from src.config import settings

# BGE models are trained with an instruction prefix on the *query* side only.
_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class LocalEmbeddings(Embeddings):
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        # Not named `model`: RAGAS reads that attribute and expects a model-id string.
        self._encoder = SentenceTransformer(model_name, device="cpu")
        self._is_bge = "bge" in model_name.lower()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self._encoder.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        q = (_QUERY_PREFIX + text) if self._is_bge else text
        return self._encoder.encode([q], normalize_embeddings=True, show_progress_bar=False)[0].tolist()


@lru_cache(maxsize=1)
def get_embeddings() -> LocalEmbeddings:
    return LocalEmbeddings(settings.embedding_model)
