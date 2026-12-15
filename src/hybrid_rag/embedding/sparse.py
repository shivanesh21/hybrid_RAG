"""Sparse BM25 embeddings via FastEmbed's ``Qdrant/bm25`` model.

The model emits term indices and weights.  Combined with Qdrant's IDF modifier
on the sparse vector field, Qdrant applies inverse document frequency at query
time.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from hybrid_rag.embedding.config import EmbeddingSettings


@dataclass(frozen=True, slots=True)
class SparseVectorData:
    """Backend-independent sparse vector representation."""

    indices: list[int]
    values: list[float]


class FastEmbedSparseEmbedder:
    """Lazy sparse embedder backed by FastEmbed's Qdrant/bm25 model."""

    _singleton: ClassVar[FastEmbedSparseEmbedder | None] = None
    _singleton_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        settings: EmbeddingSettings | None = None,
        *,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.settings = settings or EmbeddingSettings()
        self._model_factory = model_factory
        self._model: Any | None = None
        self._model_lock = threading.Lock()

    @classmethod
    def instance(cls, settings: EmbeddingSettings | None = None) -> FastEmbedSparseEmbedder:
        """Return a shared sparse embedder instance."""

        if cls._singleton is None:
            with cls._singleton_lock:
                if cls._singleton is None:
                    cls._singleton = cls(settings)
        return cls._singleton

    @property
    def model(self) -> Any:
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    self._model = self._create_model()
        return self._model

    def _create_model(self) -> Any:
        if self._model_factory is not None:
            return self._model_factory(self.settings.sparse_model_name)
        from fastembed import SparseTextEmbedding

        return SparseTextEmbedding(model_name=self.settings.sparse_model_name)

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVectorData]:
        if not texts:
            return []
        model = self.model
        vectors: list[SparseVectorData] = []
        batch_size = self.settings.sparse_batch_size
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            vectors.extend(self._convert(model.embed(batch)))
        return vectors

    def embed_query(self, query: str) -> SparseVectorData:
        model = self.model
        query_embed = getattr(model, "query_embed", None)
        if callable(query_embed):
            embeddings: Iterable[Any] = query_embed([query])
        else:
            embeddings = model.embed([query])
        vectors = self._convert(embeddings)
        if not vectors:
            raise RuntimeError("Sparse embedding model returned no vector for query.")
        return vectors[0]

    @staticmethod
    def _convert(embeddings: Iterable[Any]) -> list[SparseVectorData]:
        vectors: list[SparseVectorData] = []
        for embedding in embeddings:
            indices = [int(index) for index in embedding.indices]
            values = [float(value) for value in embedding.values]
            vectors.append(SparseVectorData(indices=indices, values=values))
        return vectors
