"""Module 6: cross-encoder re-ranking with a swappable Reranker interface."""

from hybrid_rag.reranking.config import (
    DEFAULT_CPU_MODEL,
    DEFAULT_GPU_MODEL,
    RerankSettings,
    load_rerank_settings,
)
from hybrid_rag.reranking.cross_encoder import (
    CrossEncoderReranker,
    build_reranker,
)
from hybrid_rag.reranking.interface import DisabledReranker, Reranker
from hybrid_rag.reranking.models import RerankHit, RerankResult
from hybrid_rag.reranking.service import RerankingService

__all__ = [
    "DEFAULT_CPU_MODEL",
    "DEFAULT_GPU_MODEL",
    "CrossEncoderReranker",
    "DisabledReranker",
    "RerankHit",
    "RerankResult",
    "RerankSettings",
    "Reranker",
    "RerankingService",
    "build_reranker",
    "load_rerank_settings",
]
