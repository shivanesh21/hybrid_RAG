"""Dense BGE embeddings.

The BAAI/bge-base-en-v1.5 model is loaded lazily once per process through
:meth:`BgeEmbedder.instance`.  Documents are embedded as-is; queries receive
the BGE retrieval prefix.  Vectors are L2-normalized for cosine similarity.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

from hybrid_rag.embedding.config import EmbeddingSettings
from hybrid_rag.embedding.text import format_query


def _cuda_available() -> bool:
    try:
        import torch
    except Exception:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_device(preferred: str = "auto") -> str:
    """Resolve ``auto`` to CUDA when available, otherwise CPU."""

    value = preferred.strip().lower()
    if value and value != "auto":
        return value
    return "cuda" if _cuda_available() else "cpu"


def normalize_vector(values: Sequence[float]) -> list[float]:
    """L2-normalize one vector; a zero vector is returned as-is."""

    numbers = [float(value) for value in values]
    norm = math.sqrt(sum(value * value for value in numbers))
    if norm == 0.0:
        return numbers
    return [value / norm for value in numbers]


class BgeEmbedder:
    """Singleton dense embedder backed by BAAI/bge-base-en-v1.5."""

    _singleton: ClassVar[BgeEmbedder | None] = None
    _singleton_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        settings: EmbeddingSettings | None = None,
        *,
        model_factory: Callable[[str, str], Any] | None = None,
    ) -> None:
        self.settings = settings or EmbeddingSettings()
        self._model_factory = model_factory
        self._model: Any | None = None
        self._model_lock = threading.Lock()

    @classmethod
    def instance(cls, settings: EmbeddingSettings | None = None) -> BgeEmbedder:
        """Return the process-wide singleton, creating it only once."""

        if cls._singleton is None:
            with cls._singleton_lock:
                if cls._singleton is None:
                    cls._singleton = cls(settings)
        return cls._singleton

    @property
    def model(self) -> Any:
        """Load the underlying model on first use."""

        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    self._model = self._create_model()
        return self._model

    def _create_model(self) -> Any:
        if self._model_factory is not None:
            return self._model_factory(
                self.settings.dense_model_name,
                resolve_device(self.settings.device),
            )
        device = resolve_device(self.settings.device)
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(self.settings.dense_model_name, device=device)
        model.eval()
        return model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document texts without the query prefix."""

        if not texts:
            return []
        vectors = self._encode(list(texts))
        return [normalize_vector(vector) for vector in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Embed a query with the BGE retrieval prefix applied."""

        prefixed = format_query(query, self.settings.query_prefix)
        vectors = self._encode([prefixed])
        return normalize_vector(vectors[0])

    def _encode(self, texts: list[str]) -> list[list[float]]:
        model = self.model
        raw = model.encode(
            texts,
            batch_size=self.settings.dense_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in row] for row in raw]
