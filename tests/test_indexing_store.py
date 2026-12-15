from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from qdrant_client import models

from hybrid_rag.embedding.sparse import SparseVectorData
from hybrid_rag.indexing import (
    IndexingError,
    IndexingSettings,
    QdrantVectorStore,
    VectorPoint,
)


class FakeQdrantClient:
    def __init__(
        self,
        *,
        existing: bool = False,
        dense_size: int = 768,
        distance: Any = models.Distance.COSINE,
        sparse_modifier: Any = models.Modifier.IDF,
        count: int = 0,
        fail_upserts: int = 0,
    ) -> None:
        self.create_calls: list[dict[str, Any]] = []
        self.index_calls: list[dict[str, Any]] = []
        self.upsert_attempts: list[list[Any]] = []
        self.upsert_calls: list[list[Any]] = []
        self.delete_calls: list[Any] = []
        self.count_value = count
        self.fail_upserts = fail_upserts
        self.closed = False
        self.payload_schema: dict[str, Any] = {}
        self._vector_configs: dict[str, Any] = {}
        self._sparse_configs: dict[str, Any] = {}
        self._existing: set[str] = set()
        if existing:
            self._existing.add("docs")
            self._vector_configs["docs"] = {
                "dense": models.VectorParams(size=dense_size, distance=distance)
            }
            self._sparse_configs["docs"] = {
                "bm25": models.SparseVectorParams(modifier=sparse_modifier)
            }

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self._existing

    def create_collection(self, collection_name: str, **kwargs: Any) -> bool:
        self.create_calls.append({"collection_name": collection_name, **kwargs})
        self._existing.add(collection_name)
        self._vector_configs[collection_name] = kwargs["vectors_config"]
        self._sparse_configs[collection_name] = kwargs["sparse_vectors_config"]
        return True

    def get_collection(self, collection_name: str) -> Any:
        params = SimpleNamespace(
            vectors=self._vector_configs[collection_name],
            sparse_vectors=self._sparse_configs[collection_name],
        )
        return SimpleNamespace(
            config=SimpleNamespace(params=params),
            payload_schema=dict(self.payload_schema),
        )

    def create_payload_index(self, **kwargs: Any) -> Any:
        self.index_calls.append(kwargs)
        self.payload_schema[kwargs["field_name"]] = SimpleNamespace()
        return SimpleNamespace()

    def upsert(self, **kwargs: Any) -> Any:
        points = list(kwargs["points"])
        self.upsert_attempts.append(points)
        if self.fail_upserts > 0:
            self.fail_upserts -= 1
            raise RuntimeError("transient Qdrant failure")
        self.upsert_calls.append(points)
        return SimpleNamespace(status="completed")

    def count(self, **kwargs: Any) -> Any:
        return SimpleNamespace(count=self.count_value)

    def delete(self, **kwargs: Any) -> Any:
        self.delete_calls.append(kwargs["points_selector"])
        return SimpleNamespace(status="completed")

    def close(self) -> None:
        self.closed = True


def make_point(point_id: str = "point-1", doc_id: str = "doc-1") -> VectorPoint:
    return VectorPoint(
        point_id=point_id,
        dense=[0.1, 0.2],
        sparse=SparseVectorData(indices=[1], values=[0.5]),
        payload={"doc_id": doc_id, "text": "example"},
    )


def test_ensure_collection_creates_dense_sparse_config_and_payload_indexes() -> None:
    client = FakeQdrantClient()
    store = QdrantVectorStore(IndexingSettings(), client=client)

    store.ensure_collection()

    assert len(client.create_calls) == 1
    created = client.create_calls[0]
    assert created["collection_name"] == "docs"
    dense = created["vectors_config"]["dense"]
    assert dense.size == 768
    assert dense.distance == models.Distance.COSINE
    sparse = created["sparse_vectors_config"]["bm25"]
    assert sparse.modifier == models.Modifier.IDF

    indexed_fields = {call["field_name"]: call["field_schema"] for call in client.index_calls}
    assert set(indexed_fields) == {"doc_id", "source_type", "tags", "created_at"}
    assert indexed_fields["doc_id"] == models.PayloadSchemaType.KEYWORD
    assert indexed_fields["source_type"] == models.PayloadSchemaType.KEYWORD
    assert indexed_fields["tags"] == models.PayloadSchemaType.KEYWORD
    assert indexed_fields["created_at"] == models.PayloadSchemaType.DATETIME
    assert all(call["wait"] is True for call in client.index_calls)


def test_ensure_collection_is_idempotent() -> None:
    client = FakeQdrantClient()
    store = QdrantVectorStore(IndexingSettings(), client=client)

    store.ensure_collection()
    store.ensure_collection()

    assert len(client.create_calls) == 1
    assert len(client.index_calls) == 4


def test_ensure_collection_accepts_matching_existing_collection() -> None:
    client = FakeQdrantClient(existing=True)
    store = QdrantVectorStore(IndexingSettings(), client=client)

    store.ensure_collection()

    assert client.create_calls == []
    assert len(client.index_calls) == 4


def test_existing_collection_with_wrong_dense_size_is_rejected() -> None:
    store = QdrantVectorStore(
        IndexingSettings(),
        client=FakeQdrantClient(existing=True, dense_size=384),
    )
    with pytest.raises(IndexingError, match="dense vector size"):
        store.ensure_collection()


def test_existing_collection_without_idf_modifier_is_rejected() -> None:
    store = QdrantVectorStore(
        IndexingSettings(),
        client=FakeQdrantClient(existing=True, sparse_modifier=None),
    )
    with pytest.raises(IndexingError, match="IDF modifier"):
        store.ensure_collection()


def test_upsert_batches_points_and_retries_transient_failures() -> None:
    client = FakeQdrantClient(fail_upserts=1)
    settings = IndexingSettings(
        index_batch_size=2,
        max_attempts=3,
        retry_base_delay=0,
        retry_max_delay=0,
    )
    store = QdrantVectorStore(settings, client=client)
    points = [make_point(f"point-{index}") for index in range(5)]

    indexed = store.upsert_points(points)

    assert indexed == 5
    assert [len(batch) for batch in client.upsert_calls] == [2, 2, 1]
    assert [len(batch) for batch in client.upsert_attempts] == [2, 2, 2, 1]
    first_point = client.upsert_calls[0][0]
    assert set(first_point.vector) == {"dense", "bm25"}
    assert first_point.vector["bm25"].indices == [1]
    assert first_point.vector["bm25"].values == [0.5]


def test_custom_vector_names_are_used_in_points() -> None:
    client = FakeQdrantClient()
    settings = IndexingSettings(
        dense_vector_name="semantic",
        sparse_vector_name="lexical",
    )
    store = QdrantVectorStore(settings, client=client)

    store.upsert_points([make_point()])

    point = client.upsert_calls[0][0]
    assert set(point.vector) == {"semantic", "lexical"}


def test_delete_document_filters_by_doc_id_and_returns_count() -> None:
    client = FakeQdrantClient(count=3)
    store = QdrantVectorStore(IndexingSettings(), client=client)

    removed = store.delete_document("doc-1")

    assert removed == 3
    selector = client.delete_calls[0]
    condition = selector.filter.must[0]
    assert condition.key == "doc_id"
    assert condition.match.value == "doc-1"


def test_count_document_uses_exact_filter() -> None:
    client = FakeQdrantClient(count=7)
    store = QdrantVectorStore(IndexingSettings(), client=client)

    assert store.count_document("doc-1") == 7


def test_injected_client_is_not_closed_by_store() -> None:
    client = FakeQdrantClient()
    store = QdrantVectorStore(IndexingSettings(), client=client)
    store.close()
    assert client.closed is False
