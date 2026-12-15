"""Module 3a: dense and sparse embedding models."""

from hybrid_rag.embedding.config import (
    DEFAULT_QUERY_PREFIX,
    EmbeddingSettings,
    load_embedding_settings,
)
from hybrid_rag.embedding.dense import (
    BgeEmbedder,
    normalize_vector,
    resolve_device,
)
from hybrid_rag.embedding.protocols import DenseEmbedder, SparseEmbedder
from hybrid_rag.embedding.sparse import FastEmbedSparseEmbedder, SparseVectorData
from hybrid_rag.embedding.text import format_query

__all__ = [
    "DEFAULT_QUERY_PREFIX",
    "BgeEmbedder",
    "DenseEmbedder",
    "EmbeddingSettings",
    "FastEmbedSparseEmbedder",
    "SparseEmbedder",
    "SparseVectorData",
    "format_query",
    "load_embedding_settings",
    "normalize_vector",
    "resolve_device",
]
