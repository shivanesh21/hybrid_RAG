from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from qdrant_client import models

from hybrid_rag.embedding import SparseVectorData
from hybrid_rag.query import ProcessedQuery, QueryFilters, QueryType
from hybrid_rag.retrieval import RetrievalService, RetrievalSettings


class FakeDenseEmbedder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0, 0.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [0.25, 0.75]


class FakeSparseEmbedder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[SparseVectorData]:
        return [SparseVectorData(indices=[1], values=[1.0]) for _ in texts]

    def embed_query(self, query: str) -> SparseVectorData:
        self.queries.append(query)
        return SparseVectorData(indices=[3, 7], values=[0.5, 0.25])


def make_point(
    point_id: str,
    score: float,
    *,
    text: str | None = None,
    doc_id: str = "doc-1",
) -> Any:
    return SimpleNamespace(
        id=point_id,
        score=score,
        payload={
            "text": text or f"text for {point_id}",
            "doc_id": doc_id,
            "doc_title": "Manual",
            "chunk_index": 0,
            "heading_path": ["Intro"],
            "page_start": 1,
            "source_type": "pdf",
            "tags": ["rag"],
            "created_at": "2023-05-01T00:00:00+00:00",
        },
    )


class FakeQdrantClient:
    def __init__(
        self,
        *,
        fused: list[Any] | None = None,
        dense: list[Any] | None = None,
        sparse: list[Any] | None = None,
        batch_error: Exception | None = None,
        points_error: Exception | None = None,
        batch_available: bool = True,
    ) -> None:
        self.fused_points = fused or []
        self.dense_points = dense or []
        self.sparse_points = sparse or []
        self.batch_error = batch_error
        self.points_error = points_error
        self.batch_calls: list[dict[str, Any]] = []
        self.query_calls: list[dict[str, Any]] = []
        if not batch_available:
            self.query_batch_points = None  # type: ignore[method-assign]

    def query_batch_points(self, **kwargs: Any) -> list[Any]:
        self.batch_calls.append(kwargs)
        if self.batch_error is not None:
            raise self.batch_error
        return [
            SimpleNamespace(points=self.fused_points),
            SimpleNamespace(points=self.dense_points),
            SimpleNamespace(points=self.sparse_points),
        ]

    def query_points(self, **kwargs: Any) -> Any:
        self.query_calls.append(kwargs)
        if self.points_error is not None:
            raise self.points_error
        if kwargs.get("prefetch") is not None:
            return SimpleNamespace(points=self.fused_points)
        if kwargs.get("using") == "dense":
            return SimpleNamespace(points=self.dense_points)
        return SimpleNamespace(points=self.sparse_points)


def make_processed(**overrides: Any) -> ProcessedQuery:
    values: dict[str, Any] = {
        "original_query": "what is rrf?",
        "standalone_query": "what is rrf?",
        "dense_query_text": "dense query text",
        "sparse_query_text": "sparse query text",
        "language": "en",
        "query_type": QueryType.NATURAL,
        "dense_weight": 0.55,
        "sparse_weight": 0.45,
        "filters": QueryFilters(tags=["rag"], doc_ids=["doc-1"]),
    }
    values.update(overrides)
    return ProcessedQuery(**values)


def make_service(
    client: FakeQdrantClient,
    *,
    settings: RetrievalSettings | None = None,
    dense: FakeDenseEmbedder | None = None,
    sparse: FakeSparseEmbedder | None = None,
) -> RetrievalService:
    return RetrievalService(
        settings=settings or RetrievalSettings(),
        client=client,
        dense_embedder=dense or FakeDenseEmbedder(),
        sparse_embedder=sparse or FakeSparseEmbedder(),
    )


def assert_same_filter(actual: Any, expected: Any) -> None:
    assert actual is not None
    assert actual.model_dump(mode="json") == expected.model_dump(mode="json")


def test_server_side_rrf_uses_two_prefetch_branches_and_identical_filters() -> None:
    client = FakeQdrantClient(
        fused=[make_point("d2", 0.032), make_point("d1", 0.016), make_point("d3", 0.015)],
        dense=[make_point("d1", 0.9), make_point("d2", 0.8)],
        sparse=[make_point("d2", 0.7), make_point("d3", 0.6)],
    )
    dense = FakeDenseEmbedder()
    sparse = FakeSparseEmbedder()
    service = make_service(client, dense=dense, sparse=sparse)
    processed = make_processed()
    expected_filter = processed.filters.to_qdrant_filter()

    result = service.retrieve(processed)

    assert dense.queries == ["dense query text"]
    assert sparse.queries == ["sparse query text"]
    assert result.server_side_fusion is True
    assert result.fusion_method == "rrf"
    assert result.dense_count == 2
    assert result.sparse_count == 2
    assert [c.point_id for c in result.candidates] == ["d2", "d1", "d3"]

    assert len(client.batch_calls) == 1
    requests = client.batch_calls[0]["requests"]
    assert client.batch_calls[0]["collection_name"] == "docs"
    assert len(requests) == 3

    fused_request, dense_request, sparse_request = requests
    assert isinstance(fused_request.query, models.FusionQuery)
    assert fused_request.query.fusion is models.Fusion.RRF
    assert fused_request.limit == 30
    assert len(fused_request.prefetch) == 2
    dense_prefetch, sparse_prefetch = fused_request.prefetch
    assert dense_prefetch.using == "dense"
    assert dense_prefetch.limit == 50
    assert dense_prefetch.query == [0.25, 0.75]
    assert sparse_prefetch.using == "bm25"
    assert sparse_prefetch.limit == 50
    assert sparse_prefetch.query == models.SparseVector(indices=[3, 7], values=[0.5, 0.25])

    assert dense_request.using == "dense"
    assert dense_request.limit == 50
    assert dense_request.query == [0.25, 0.75]
    assert sparse_request.using == "bm25"
    assert sparse_request.limit == 50
    assert sparse_request.query == models.SparseVector(indices=[3, 7], values=[0.5, 0.25])

    for qdrant_filter in (
        fused_request.filter,
        dense_request.filter,
        sparse_request.filter,
        dense_prefetch.filter,
        sparse_prefetch.filter,
    ):
        assert_same_filter(qdrant_filter, expected_filter)

    by_id = {c.point_id: c for c in result.candidates}
    assert by_id["d2"].dense_rank == 2
    assert by_id["d2"].sparse_rank == 1
    assert by_id["d2"].dense_score == pytest.approx(0.8)
    assert by_id["d2"].sparse_score == pytest.approx(0.7)
    assert by_id["d2"].fused_score == pytest.approx(0.032)
    assert by_id["d2"].labels == ["keyword", "semantic"]
    assert by_id["d2"].match_label == "keyword + semantic"
    assert by_id["d1"].labels == ["semantic"]
    assert by_id["d3"].labels == ["keyword"]


def test_server_side_rrf_without_batch_api_uses_query_points() -> None:
    client = FakeQdrantClient(
        fused=[make_point("p1", 0.03)],
        dense=[make_point("p1", 0.9)],
        sparse=[make_point("p1", 0.5)],
        batch_available=False,
    )
    service = make_service(client)

    result = service.retrieve(make_processed())

    assert result.server_side_fusion is True
    assert client.batch_calls == []
    assert len(client.query_calls) == 3
    fused_call, dense_call, sparse_call = client.query_calls
    assert isinstance(fused_call["query"], models.FusionQuery)
    assert fused_call["query"].fusion is models.Fusion.RRF
    assert len(fused_call["prefetch"]) == 2
    assert dense_call["using"] == "dense"
    assert sparse_call["using"] == "bm25"
    expected_filter = make_processed().filters.to_qdrant_filter()
    for call in client.query_calls:
        assert_same_filter(call["query_filter"], expected_filter)
    assert result.candidates[0].labels == ["keyword", "semantic"]
    assert result.candidates[0].dense_rank == 1
    assert result.candidates[0].sparse_rank == 1


def test_python_rrf_fallback_when_server_fusion_disabled() -> None:
    client = FakeQdrantClient(
        dense=[make_point("d1", 0.9), make_point("d2", 0.8)],
        sparse=[make_point("d2", 0.7), make_point("d3", 0.6)],
    )
    service = make_service(
        client,
        settings=RetrievalSettings(server_side_fusion=False),
    )
    result = service.retrieve(make_processed())

    assert result.server_side_fusion is False
    assert client.batch_calls == []
    assert len(client.query_calls) == 2
    dense_call, sparse_call = client.query_calls
    assert dense_call["using"] == "dense"
    assert dense_call["limit"] == 50
    assert sparse_call["using"] == "bm25"
    assert sparse_call["limit"] == 50
    expected_filter = make_processed().filters.to_qdrant_filter()
    assert_same_filter(dense_call["query_filter"], expected_filter)
    assert_same_filter(sparse_call["query_filter"], expected_filter)

    assert [c.point_id for c in result.candidates] == ["d2", "d1", "d3"]
    by_id = {c.point_id: c for c in result.candidates}
    assert by_id["d2"].fused_score == pytest.approx(1 / 62 + 1 / 61)
    assert by_id["d2"].labels == ["keyword", "semantic"]
    assert by_id["d1"].labels == ["semantic"]
    assert by_id["d3"].labels == ["keyword"]


def test_weighted_rrf_uses_configured_dense_sparse_weights() -> None:
    client = FakeQdrantClient(
        dense=[make_point("d1", 0.9), make_point("d2", 0.8)],
        sparse=[make_point("s1", 0.7), make_point("d2", 0.6)],
    )
    settings = RetrievalSettings(
        fusion_method="weighted_rrf",
        dense_weight=0.6,
        sparse_weight=0.4,
    )
    service = make_service(client, settings=settings)
    result = service.retrieve(make_processed())

    assert result.fusion_method == "weighted_rrf"
    assert result.server_side_fusion is False
    by_id = {c.point_id: c for c in result.candidates}
    assert by_id["d1"].fused_score == pytest.approx(0.6 / 61)
    assert by_id["s1"].fused_score == pytest.approx(0.4 / 61)
    assert by_id["d2"].fused_score == pytest.approx(0.6 / 62 + 0.4 / 62)
    assert [c.point_id for c in result.candidates][:2] == ["d2", "d1"]


def test_custom_rrf_k_uses_python_fusion_with_warning() -> None:
    client = FakeQdrantClient(
        dense=[make_point("d1", 0.9)],
        sparse=[make_point("s1", 0.8)],
    )
    settings = RetrievalSettings(rrf_k=10)
    service = make_service(client, settings=settings)
    result = service.retrieve(make_processed())

    assert result.server_side_fusion is False
    assert client.batch_calls == []
    assert any("custom rrf_k" in warning for warning in result.warnings)
    by_id = {c.point_id: c for c in result.candidates}
    assert by_id["d1"].fused_score == pytest.approx(1 / 11)
    assert by_id["s1"].fused_score == pytest.approx(1 / 11)


def test_server_side_failure_falls_back_to_python_rrf() -> None:
    client = FakeQdrantClient(
        fused=[make_point("fused", 0.03)],
        dense=[make_point("d1", 0.9)],
        sparse=[make_point("s1", 0.8)],
        batch_error=RuntimeError("query api unavailable"),
    )
    service = make_service(client)
    result = service.retrieve(make_processed())

    assert result.server_side_fusion is False
    assert any("Server-side fusion failed" in warning for warning in result.warnings)
    assert [c.point_id for c in result.candidates if c.point_id != "fused"]
    assert {c.point_id for c in result.candidates} == {"d1", "s1"}
    assert len(client.query_calls) == 2


def test_dense_only_skips_sparse_embedding_and_query() -> None:
    client = FakeQdrantClient(
        dense=[make_point("d1", 0.9), make_point("d2", 0.8)],
    )
    dense = FakeDenseEmbedder()
    sparse = FakeSparseEmbedder()
    service = make_service(
        client,
        settings=RetrievalSettings(fusion_method="dense_only", fusion_top_n=1),
        dense=dense,
        sparse=sparse,
    )
    result = service.retrieve(make_processed())

    assert dense.queries == ["dense query text"]
    assert sparse.queries == []
    assert len(client.query_calls) == 1
    assert client.query_calls[0]["using"] == "dense"
    assert result.dense_count == 2
    assert result.sparse_count == 0
    assert len(result.candidates) == 1
    candidate = result.candidates[0]
    assert candidate.point_id == "d1"
    assert candidate.labels == ["semantic"]
    assert candidate.dense_rank == 1
    assert candidate.sparse_rank is None
    assert candidate.fused_score == pytest.approx(0.9)


def test_bm25_only_skips_dense_embedding_and_query() -> None:
    client = FakeQdrantClient(sparse=[make_point("s1", 0.7), make_point("s2", 0.6)])
    dense = FakeDenseEmbedder()
    sparse = FakeSparseEmbedder()
    service = make_service(
        client,
        settings=RetrievalSettings(fusion_method="bm25_only"),
        dense=dense,
        sparse=sparse,
    )
    result = service.retrieve(make_processed())

    assert dense.queries == []
    assert sparse.queries == ["sparse query text"]
    assert len(client.query_calls) == 1
    assert client.query_calls[0]["using"] == "bm25"
    assert result.dense_count == 0
    assert result.sparse_count == 2
    assert [c.point_id for c in result.candidates] == ["s1", "s2"]
    assert all(c.labels == ["keyword"] for c in result.candidates)
    assert result.candidates[0].fused_score == pytest.approx(0.7)


def test_deduplicates_and_truncates_to_fusion_top_n() -> None:
    client = FakeQdrantClient(
        fused=[
            make_point("p1", 0.05, text="same text in chunk", doc_id="doc-1"),
            make_point("p2", 0.04, text="same text in chunk", doc_id="doc-1"),
            make_point("p3", 0.03, text="other document same text", doc_id="doc-2"),
            make_point("p4", 0.02, text="different content", doc_id="doc-1"),
        ],
        dense=[make_point("p1", 0.9)],
        sparse=[make_point("p1", 0.9)],
    )
    service = make_service(
        client,
        settings=RetrievalSettings(fusion_top_n=2),
    )
    result = service.retrieve(make_processed())

    assert result.deduplicated == 1
    assert [c.point_id for c in result.candidates] == ["p1", "p3"]


def test_mmr_is_applied_when_enabled() -> None:
    client = FakeQdrantClient(
        fused=[
            make_point("a", 0.030, text="alpha beta gamma", doc_id="d1"),
            make_point("b", 0.029, text="alpha beta gamma delta", doc_id="d1"),
            make_point("c", 0.028, text="quantum physics", doc_id="d2"),
        ],
        dense=[make_point("a", 0.9)],
        sparse=[make_point("a", 0.9)],
    )
    service = make_service(
        client,
        settings=RetrievalSettings(
            deduplicate=False,
            mmr_enabled=True,
            mmr_lambda=0.5,
        ),
    )
    result = service.retrieve(make_processed())

    assert result.mmr_applied is True
    assert [c.point_id for c in result.candidates] == ["a", "c", "b"]
