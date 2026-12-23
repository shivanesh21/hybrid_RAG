"""Module 5: hybrid dense + sparse retrieval, fusion, dedup and MMR."""

from hybrid_rag.retrieval.config import RetrievalSettings, load_retrieval_settings
from hybrid_rag.retrieval.errors import RetrievalError
from hybrid_rag.retrieval.fusion import (
    BranchHit,
    annotate_fused_hits,
    branch_hits_from_points,
    deduplicate_candidates,
    fuse_hybrid_hits,
    labels_for,
    mmr_reorder,
    rank_single_branch,
    text_overlap,
)
from hybrid_rag.retrieval.models import RetrievalCandidate, RetrievalResult
from hybrid_rag.retrieval.service import RetrievalService

__all__ = [
    "BranchHit",
    "RetrievalCandidate",
    "RetrievalError",
    "RetrievalResult",
    "RetrievalService",
    "RetrievalSettings",
    "annotate_fused_hits",
    "branch_hits_from_points",
    "deduplicate_candidates",
    "fuse_hybrid_hits",
    "labels_for",
    "load_retrieval_settings",
    "mmr_reorder",
    "rank_single_branch",
    "text_overlap",
]
