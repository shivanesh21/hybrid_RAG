"""Module 5 hybrid retrieval, fusion and result post-processing."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hybrid_rag.embedding.config import EmbeddingSettings, load_embedding_settings
from hybrid_rag.embedding.dense import BgeEmbedder
from hybrid_rag.embedding.protocols import DenseEmbedder, SparseEmbedder
from hybrid_rag.embedding.sparse import FastEmbedSparseEmbedder, SparseVectorData
from hybrid_rag.indexing.config import IndexingSettings, load_indexing_settings
from hybrid_rag.query.models import ProcessedQuery
from hybrid_rag.retrieval.config import RetrievalSettings, load_retrieval_settings
from hybrid_rag.retrieval.errors import RetrievalError
from hybrid_rag.retrieval.fusion import (
    BranchHit,
    annotate_fused_hits,
    branch_hits_from_points,
    deduplicate_candidates,
    fuse_hybrid_hits,
    mmr_reorder,
    rank_single_branch,
)
from hybrid_rag.retrieval.models import RetrievalCandidate, RetrievalResult


def _response_points(response: Any) -> list[Any]:
    points = getattr(response, "points", response)
    if points is None:
        return []
    return list(points)


class RetrievalService:
    """Retrieve dense and sparse candidates from Qdrant and fuse them.

    Server-side RRF is preferred: a Qdrant Query API request with two
    ``Prefetch`` branches (dense and sparse) is merged with
    ``FusionQuery(fusion=Fusion.RRF)``.  Branch queries with the same payload
    filter annotate each fused point with its per-ranker rank and score.
    Python-side RRF is always available as a fallback and is used for
    weighted RRF (dense 0.6 / sparse 0.4 by default), non-default ``rrf_k``,
    and the ``dense_only``/``bm25_only`` experiments.
    """

    def __init__(
        self,
        settings: RetrievalSettings | None = None,
        *,
        indexing_settings: IndexingSettings | None = None,
        embedding_settings: EmbeddingSettings | None = None,
        config_path: str | Path | None = None,
        client: Any | None = None,
        dense_embedder: DenseEmbedder | None = None,
        sparse_embedder: SparseEmbedder | None = None,
    ) -> None:
        self.settings = settings or load_retrieval_settings(config_path)
        self.indexing_settings = indexing_settings or load_indexing_settings(config_path)
        self.embedding_settings = embedding_settings or load_embedding_settings(config_path)
        self._client = client
        self._owns_client = client is None
        self.dense = dense_embedder or BgeEmbedder.instance(self.embedding_settings)
        self.sparse = sparse_embedder or FastEmbedSparseEmbedder.instance(self.embedding_settings)

    @property
    def client(self) -> Any:
        """Return the Qdrant client, creating it lazily on first use."""

        if self._client is None:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(
                url=self.indexing_settings.qdrant_url,
                api_key=self.indexing_settings.qdrant_api_key,
                timeout=int(self.indexing_settings.qdrant_timeout_seconds),
            )
        return self._client

    def retrieve(self, processed: ProcessedQuery) -> RetrievalResult:
        """Retrieve, fuse and post-process candidates for a processed query."""

        settings = self.settings
        qdrant_filter = processed.filters.to_qdrant_filter()
        warnings: list[str] = []
        dense_count = 0
        sparse_count = 0
        server_side_used = False
        method = settings.fusion_method

        if method == "dense_only":
            dense_vector = self.dense.embed_query(processed.dense_query_text)
            dense_hits = self._query_dense(
                dense_vector,
                qdrant_filter=qdrant_filter,
                limit=settings.dense_top_k,
            )
            dense_count = len(dense_hits)
            candidates = rank_single_branch(dense_hits, branch="dense")
        elif method == "bm25_only":
            sparse_vector = self.sparse.embed_query(processed.sparse_query_text)
            sparse_hits = self._query_sparse(
                sparse_vector,
                qdrant_filter=qdrant_filter,
                limit=settings.sparse_top_k,
            )
            sparse_count = len(sparse_hits)
            candidates = rank_single_branch(sparse_hits, branch="sparse")
        else:
            dense_vector = self.dense.embed_query(processed.dense_query_text)
            sparse_vector = self.sparse.embed_query(processed.sparse_query_text)
            use_server_side = (
                method == "rrf" and settings.server_side_fusion and settings.rrf_k == 60
            )
            if (
                method == "rrf"
                and settings.server_side_fusion
                and settings.rrf_k != 60
                and not warnings
            ):
                warnings.append(
                    "Server-side FusionQuery uses RRF k=60; custom rrf_k uses Python RRF."
                )

            if use_server_side:
                try:
                    (
                        candidates,
                        dense_count,
                        sparse_count,
                    ) = self._retrieve_server_side_rrf(
                        dense_vector,
                        sparse_vector,
                        qdrant_filter=qdrant_filter,
                        dense_limit=settings.dense_top_k,
                        sparse_limit=settings.sparse_top_k,
                        fused_limit=settings.fusion_top_n,
                    )
                    server_side_used = True
                except Exception as exc:
                    warnings.append(
                        "Server-side fusion failed; falling back to Python RRF: " f"{exc}"
                    )
                    candidates, dense_count, sparse_count = self._retrieve_python_fusion(
                        dense_vector,
                        sparse_vector,
                        qdrant_filter=qdrant_filter,
                        dense_limit=settings.dense_top_k,
                        sparse_limit=settings.sparse_top_k,
                    )
            else:
                candidates, dense_count, sparse_count = self._retrieve_python_fusion(
                    dense_vector,
                    sparse_vector,
                    qdrant_filter=qdrant_filter,
                    dense_limit=settings.dense_top_k,
                    sparse_limit=settings.sparse_top_k,
                )

        deduplicated = 0
        if settings.deduplicate:
            candidates, deduplicated = deduplicate_candidates(
                candidates,
                threshold=settings.dedup_overlap_threshold,
            )
        mmr_applied = False
        if settings.mmr_enabled and len(candidates) > 1:
            candidates = mmr_reorder(candidates, lambda_=settings.mmr_lambda)
            mmr_applied = True
        candidates = candidates[: settings.fusion_top_n]

        return RetrievalResult(
            query=processed.standalone_query,
            candidates=candidates,
            dense_count=dense_count,
            sparse_count=sparse_count,
            fusion_method=method,
            rrf_k=settings.rrf_k,
            fusion_top_n=settings.fusion_top_n,
            server_side_fusion=server_side_used,
            deduplicated=deduplicated,
            mmr_applied=mmr_applied,
            warnings=warnings,
        )

    # Qdrant branch helpers --------------------------------------------------
    def _query_dense(
        self,
        vector: Sequence[float],
        *,
        qdrant_filter: Any,
        limit: int,
    ) -> list[BranchHit]:
        response = self.client.query_points(
            collection_name=self.indexing_settings.collection_name,
            query=list(vector),
            using=self.indexing_settings.dense_vector_name,
            query_filter=qdrant_filter,
            limit=limit,
            with_payload=True,
        )
        return branch_hits_from_points(_response_points(response))

    def _query_sparse(
        self,
        vector: SparseVectorData,
        *,
        qdrant_filter: Any,
        limit: int,
    ) -> list[BranchHit]:
        from qdrant_client import models

        sparse_query = models.SparseVector(
            indices=list(vector.indices),
            values=list(vector.values),
        )
        response = self.client.query_points(
            collection_name=self.indexing_settings.collection_name,
            query=sparse_query,
            using=self.indexing_settings.sparse_vector_name,
            query_filter=qdrant_filter,
            limit=limit,
            with_payload=True,
        )
        return branch_hits_from_points(_response_points(response))

    def _retrieve_python_fusion(
        self,
        dense_vector: Sequence[float],
        sparse_vector: SparseVectorData,
        *,
        qdrant_filter: Any,
        dense_limit: int,
        sparse_limit: int,
    ) -> tuple[list[RetrievalCandidate], int, int]:
        dense_hits = self._query_dense(
            dense_vector,
            qdrant_filter=qdrant_filter,
            limit=dense_limit,
        )
        sparse_hits = self._query_sparse(
            sparse_vector,
            qdrant_filter=qdrant_filter,
            limit=sparse_limit,
        )
        weights: Sequence[float] | None = None
        if self.settings.fusion_method == "weighted_rrf":
            weights = [self.settings.dense_weight, self.settings.sparse_weight]
        candidates = fuse_hybrid_hits(
            dense_hits,
            sparse_hits,
            k=self.settings.rrf_k,
            weights=weights,
        )
        return candidates, len(dense_hits), len(sparse_hits)

    def _retrieve_server_side_rrf(
        self,
        dense_vector: Sequence[float],
        sparse_vector: SparseVectorData,
        *,
        qdrant_filter: Any,
        dense_limit: int,
        sparse_limit: int,
        fused_limit: int,
    ) -> tuple[list[RetrievalCandidate], int, int]:
        from qdrant_client import models

        dense_name = self.indexing_settings.dense_vector_name
        sparse_name = self.indexing_settings.sparse_vector_name
        collection = self.indexing_settings.collection_name
        sparse_query = models.SparseVector(
            indices=list(sparse_vector.indices),
            values=list(sparse_vector.values),
        )
        dense_prefetch = models.Prefetch(
            query=list(dense_vector),
            using=dense_name,
            filter=qdrant_filter,
            limit=dense_limit,
        )
        sparse_prefetch = models.Prefetch(
            query=sparse_query,
            using=sparse_name,
            filter=qdrant_filter,
            limit=sparse_limit,
        )
        fused_query = models.FusionQuery(fusion=models.Fusion.RRF)

        batch_fn = getattr(self.client, "query_batch_points", None)
        if callable(batch_fn):
            requests = [
                models.QueryRequest(
                    prefetch=[dense_prefetch, sparse_prefetch],
                    query=fused_query,
                    filter=qdrant_filter,
                    limit=fused_limit,
                    with_payload=True,
                ),
                models.QueryRequest(
                    query=list(dense_vector),
                    using=dense_name,
                    filter=qdrant_filter,
                    limit=dense_limit,
                    with_payload=True,
                ),
                models.QueryRequest(
                    query=sparse_query,
                    using=sparse_name,
                    filter=qdrant_filter,
                    limit=sparse_limit,
                    with_payload=True,
                ),
            ]
            responses = list(batch_fn(collection_name=collection, requests=requests))
            if len(responses) != 3:
                raise RetrievalError(
                    "query_batch_points returned an unexpected number of responses."
                )
            fused_points, dense_points, sparse_points = (
                _response_points(response) for response in responses
            )
        else:
            fused_points = _response_points(
                self.client.query_points(
                    collection_name=collection,
                    prefetch=[dense_prefetch, sparse_prefetch],
                    query=fused_query,
                    query_filter=qdrant_filter,
                    limit=fused_limit,
                    with_payload=True,
                )
            )
            dense_points = _response_points(
                self.client.query_points(
                    collection_name=collection,
                    query=list(dense_vector),
                    using=dense_name,
                    query_filter=qdrant_filter,
                    limit=dense_limit,
                    with_payload=True,
                )
            )
            sparse_points = _response_points(
                self.client.query_points(
                    collection_name=collection,
                    query=sparse_query,
                    using=sparse_name,
                    query_filter=qdrant_filter,
                    limit=sparse_limit,
                    with_payload=True,
                )
            )

        dense_hits = branch_hits_from_points(dense_points)
        sparse_hits = branch_hits_from_points(sparse_points)
        candidates = annotate_fused_hits(
            fused_points=fused_points,
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
        )
        return candidates, len(dense_hits), len(sparse_hits)

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            close = getattr(self._client, "close", None)
            if callable(close):
                close()
        self._client = None

    def __enter__(self) -> RetrievalService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
