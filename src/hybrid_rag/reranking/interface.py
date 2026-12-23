"""Reranker interface and the disabled pass-through implementation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from hybrid_rag.reranking.config import RerankSettings
from hybrid_rag.reranking.models import RerankHit, RerankResult
from hybrid_rag.retrieval.models import RetrievalCandidate


@runtime_checkable
class Reranker(Protocol):
    """Pluggable reranker interface (CrossEncoder, Cohere, disabled, ...).

    Implementations expose their identifying metadata, warm the model once at
    startup, and score all supplied candidates in one ``rerank`` call.
    """

    @property
    def name(self) -> str: ...

    @property
    def model_name(self) -> str | None: ...

    @property
    def device(self) -> str | None: ...

    def warm_up(self) -> None: ...

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalCandidate],
        *,
        top_k: int | None = None,
    ) -> RerankResult: ...


class DisabledReranker:
    """Pass-through reranker preserving the fused/retrieval order."""

    def __init__(self, settings: RerankSettings | None = None) -> None:
        self.settings = settings or RerankSettings()

    @property
    def name(self) -> str:
        return "disabled"

    @property
    def model_name(self) -> str | None:
        return None

    @property
    def device(self) -> str | None:
        return None

    def warm_up(self) -> None:
        return None

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalCandidate],
        *,
        top_k: int | None = None,
    ) -> RerankResult:
        limit = top_k if top_k is not None else self.settings.top_k
        if limit < 1:
            raise ValueError("top_k must be at least 1")
        items = list(candidates)
        selected = items[:limit]
        hits = [
            RerankHit(
                candidate=candidate,
                rerank_score=candidate.fused_score,
                rank=rank,
            )
            for rank, candidate in enumerate(selected, start=1)
        ]
        return RerankResult(
            query=query,
            results=hits,
            top_k=limit,
            candidate_count=len(items),
            best_score=hits[0].rerank_score if hits else None,
            score_threshold=self.settings.score_threshold,
            low_confidence=not hits,
            reranker=self.name,
            model_name=self.model_name,
            device=self.device,
            warnings=["Re-ranking is disabled; returning fused retrieval order."],
        )
