"""Public models returned by Module 6 re-ranking."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from hybrid_rag.retrieval.models import RetrievalCandidate


class RerankHit(BaseModel):
    """One candidate scored and ranked by a reranker."""

    model_config = ConfigDict(extra="forbid")

    candidate: RetrievalCandidate
    rerank_score: float
    rank: int = Field(ge=1)


class RerankResult(BaseModel):
    """Top-K reranked candidates plus low-confidence abstention signal."""

    model_config = ConfigDict(extra="forbid")

    query: str
    results: list[RerankHit] = Field(default_factory=list)
    top_k: int = Field(default=6, ge=1)
    candidate_count: int = Field(default=0, ge=0)
    best_score: float | None = None
    score_threshold: float = 0.0
    low_confidence: bool = False
    reranker: str = ""
    model_name: str | None = None
    device: str | None = None
    warnings: list[str] = Field(default_factory=list)
