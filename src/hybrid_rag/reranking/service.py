"""End-to-end Module 6 re-ranking service with thread-pool async support."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from hybrid_rag.reranking.config import RerankSettings, load_rerank_settings
from hybrid_rag.reranking.cross_encoder import build_reranker
from hybrid_rag.reranking.interface import Reranker
from hybrid_rag.reranking.models import RerankResult
from hybrid_rag.retrieval.models import RetrievalCandidate, RetrievalResult


class RerankingService:
    """Apply a pluggable :class:`Reranker` to the fused top candidates.

    The cross-encoder is loaded and warmed once when the service starts.  The
    synchronous ``rerank`` method is convenient for scripts and workers, while
    ``rerank_async`` dispatches inference to a thread pool so an asyncio event
    loop is never blocked.
    """

    def __init__(
        self,
        settings: RerankSettings | None = None,
        *,
        config_path: str | Path | None = None,
        reranker: Reranker | None = None,
        warm_up: bool | None = None,
    ) -> None:
        self.settings = settings or load_rerank_settings(config_path)
        self.reranker: Reranker = reranker or build_reranker(self.settings)
        self._executor = ThreadPoolExecutor(
            max_workers=self.settings.max_workers,
            thread_name_prefix="hybrid-rag-rerank",
        )
        self._closed = False
        should_warm_up = self.settings.warm_up_on_start if warm_up is None else warm_up
        if should_warm_up:
            self.reranker.warm_up()

    def warm_up(self) -> None:
        """Warm the underlying model if it was constructed lazily."""

        self.reranker.warm_up()

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalCandidate],
        *,
        top_k: int | None = None,
    ) -> RerankResult:
        """Score the first ``candidate_limit`` fused candidates and keep top K."""

        limited = list(candidates)[: self.settings.candidate_limit]
        limit = top_k if top_k is not None else self.settings.top_k
        return self.reranker.rerank(query, limited, top_k=limit)

    async def rerank_async(
        self,
        query: str,
        candidates: Sequence[RetrievalCandidate],
        *,
        top_k: int | None = None,
    ) -> RerankResult:
        """Run re-ranking in the thread pool without blocking the event loop."""

        limited = list(candidates)[: self.settings.candidate_limit]
        limit = top_k if top_k is not None else self.settings.top_k
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            partial(self.reranker.rerank, query, limited, top_k=limit),
        )

    def rerank_result(
        self,
        result: RetrievalResult,
        *,
        top_k: int | None = None,
    ) -> RerankResult:
        """Re-rank candidates from a :class:`RetrievalResult`."""

        return self.rerank(result.query, result.candidates, top_k=top_k)

    async def rerank_result_async(
        self,
        result: RetrievalResult,
        *,
        top_k: int | None = None,
    ) -> RerankResult:
        """Async counterpart of :meth:`rerank_result`."""

        return await self.rerank_async(result.query, result.candidates, top_k=top_k)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> RerankingService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
