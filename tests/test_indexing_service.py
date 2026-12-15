from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from hybrid_rag.chunking import ChunkingService, ChunkingSettings
from hybrid_rag.embedding import EmbeddingSettings
from hybrid_rag.embedding.sparse import SparseVectorData
from hybrid_rag.indexing import (
    IndexingError,
    IndexingService,
    IndexingSettings,
    InMemoryDocumentStateStore,
    InMemoryJobTracker,
    JobState,
    VectorPoint,
)
from hybrid_rag.ingestion import IngestionService, IngestionSettings, InMemoryDocumentRegistry
from hybrid_rag.ingestion.models import DocumentInfo, IngestionResult, RawBlock

SHA_A = "a" * 64
SHA_B = "b" * 64
CREATED_AT = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


class FakeDenseEmbedder:
    def __init__(self, *, fail: bool = False) -> None:
        self.document_texts: list[str] = []
        self.queries: list[str] = []
        self.fail = fail

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_texts.extend(texts)
        if self.fail:
            raise RuntimeError("dense failed")
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [1.0, 0.0]


class FakeSparseEmbedder:
    def __init__(self) -> None:
        self.document_texts: list[str] = []
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[SparseVectorData]:
        self.document_texts.extend(texts)
        return [SparseVectorData(indices=[index], values=[1.0]) for index, _ in enumerate(texts)]

    def embed_query(self, query: str) -> SparseVectorData:
        self.queries.append(query)
        return SparseVectorData(indices=[99], values=[1.0])


class FakeStore:
    def __init__(self) -> None:
        self.points: dict[str, VectorPoint] = {}
        self.deleted: list[str] = []
        self.batch_sizes: list[int | None] = []
        self.upsert_calls = 0
        self.closed = False

    def upsert_points(
        self,
        points: list[VectorPoint],
        *,
        batch_size: int | None = None,
        on_retry: Any = None,
    ) -> int:
        self.upsert_calls += 1
        self.batch_sizes.append(batch_size)
        for point in points:
            self.points[point.point_id] = point
        return len(points)

    def delete_document(self, doc_id: str, *, on_retry: Any = None) -> int:
        self.deleted.append(doc_id)
        matching = [
            point_id for point_id, point in self.points.items() if point.payload["doc_id"] == doc_id
        ]
        for point_id in matching:
            del self.points[point_id]
        return len(matching)

    def count_document(self, doc_id: str) -> int:
        return sum(1 for point in self.points.values() if point.payload["doc_id"] == doc_id)

    def close(self) -> None:
        self.closed = True


class RecordingJobTracker(InMemoryJobTracker):
    def __init__(self) -> None:
        super().__init__()
        self.transitions: list[JobState] = []
        self.created_job_ids: list[str] = []

    def create_job(self, **kwargs: Any) -> Any:
        job = super().create_job(**kwargs)
        self.transitions.append(job.state)
        self.created_job_ids.append(job.job_id)
        return job

    def transition(self, job_id: str, state: JobState, *, error: str | None = None) -> Any:
        job = super().transition(job_id, state, error=error)
        self.transitions.append(job.state)
        return job


class UnusedIngestion:
    def ingest(self, *args: Any, **kwargs: Any) -> IngestionResult:
        raise AssertionError("ingestion should not be called")

    def close(self) -> None:
        return None


def make_result(
    *,
    doc_id: str = "doc_test",
    sha256: str = SHA_A,
    source: str = "/tmp/manual.txt",
    mime_type: str = "text/plain",
    text: str = "Hybrid retrieval combines dense and sparse search.",
    blocks: list[RawBlock] | None = None,
) -> IngestionResult:
    document = DocumentInfo(
        doc_id=doc_id,
        sha256=sha256,
        source=source,
        mime_type=mime_type,
        size_bytes=len(text),
        page_count=1,
        created_at=CREATED_AT,
    )
    return IngestionResult(
        status="indexed",
        document=document,
        blocks=(
            blocks
            if blocks is not None
            else [
                RawBlock(
                    doc_id=doc_id,
                    page=1,
                    block_type="paragraph",
                    heading_path=["Introduction"],
                    text=text,
                )
            ]
        ),
    )


def make_service(
    *,
    store: FakeStore | None = None,
    dense: FakeDenseEmbedder | None = None,
    sparse: FakeSparseEmbedder | None = None,
    tracker: RecordingJobTracker | None = None,
    states: InMemoryDocumentStateStore | None = None,
    ingestion: Any = None,
) -> IndexingService:
    settings = IndexingSettings(
        state_backend="memory",
        vector_size=2,
        index_batch_size=2,
        max_attempts=1,
        retry_base_delay=0,
        retry_max_delay=0,
    )
    return IndexingService(
        settings=settings,
        embedding_settings=EmbeddingSettings(dense_batch_size=2, sparse_batch_size=2),
        store=store or FakeStore(),
        dense_embedder=dense or FakeDenseEmbedder(),
        sparse_embedder=sparse or FakeSparseEmbedder(),
        job_tracker=tracker or RecordingJobTracker(),
        document_state_store=states or InMemoryDocumentStateStore(),
        ingestion_service=ingestion or UnusedIngestion(),
        chunking_service=ChunkingService(
            settings=ChunkingSettings(
                chunk_size=80,
                overlap=10,
                min_chunk_tokens=1,
            )
        ),
    )


def test_index_result_runs_full_lifecycle_and_builds_hybrid_points() -> None:
    store = FakeStore()
    dense = FakeDenseEmbedder()
    sparse = FakeSparseEmbedder()
    tracker = RecordingJobTracker()
    states = InMemoryDocumentStateStore()
    service = make_service(
        store=store,
        dense=dense,
        sparse=sparse,
        tracker=tracker,
        states=states,
    )

    outcome = service.index_result(
        make_result(),
        doc_title="Manual",
        tags=["rag", "hybrid"],
    )

    assert tracker.transitions == [
        JobState.QUEUED,
        JobState.PARSING,
        JobState.CHUNKING,
        JobState.EMBEDDING,
        JobState.INDEXING,
        JobState.DONE,
    ]
    assert outcome.status == "indexed"
    assert outcome.job.state is JobState.DONE
    assert outcome.chunk_count == 1
    assert outcome.indexed_count == 1
    assert outcome.deleted_existing is False
    assert len(store.points) == 1
    assert store.upsert_calls == 1
    assert store.batch_sizes == [2]

    point = next(iter(store.points.values()))
    assert str(uuid.UUID(point.point_id)) == point.point_id
    assert point.payload["doc_id"] == "doc_test"
    assert point.payload["doc_title"] == "Manual"
    assert point.payload["source_type"] == "text"
    assert point.payload["tags"] == ["rag", "hybrid"]
    assert point.payload["text"] == "Hybrid retrieval combines dense and sparse search."
    assert point.payload["created_at"] == CREATED_AT.isoformat()
    assert point.payload["heading_path"] == ["Introduction"]

    # Documents are embedded from the breadcrumb text, never with the query
    # prefix that is reserved for retrieval queries.
    assert dense.document_texts == [
        "Introduction: Hybrid retrieval combines dense and sparse search."
    ]
    assert sparse.document_texts == dense.document_texts
    assert not dense.document_texts[0].startswith("Represent this sentence")

    state = states.get("doc_test")
    assert state is not None
    assert state.source == "/tmp/manual.txt"
    assert state.point_count == 1


def test_reindexing_same_hash_is_idempotent_and_does_not_delete() -> None:
    store = FakeStore()
    service = make_service(store=store)
    result = make_result()

    first = service.index_result(result)
    second = service.index_result(result)

    assert first.status == "indexed"
    assert second.status == "reindexed"
    assert second.deleted_existing is False
    assert store.deleted == []
    assert store.upsert_calls == 2
    assert len(store.points) == 1


def test_changed_hash_with_stable_doc_id_deletes_then_inserts() -> None:
    store = FakeStore()
    service = make_service(store=store)

    service.index_result(make_result(doc_id="doc_stable", text="First content."))
    outcome = service.index_result(
        make_result(doc_id="doc_stable", sha256=SHA_B, text="Second content.")
    )

    assert outcome.status == "reindexed"
    assert outcome.deleted_existing is True
    assert store.deleted == ["doc_stable"]
    assert len(store.points) == 1
    point = next(iter(store.points.values()))
    assert point.payload["text"] == "Second content."


def test_changed_hash_for_same_source_deletes_old_content_hash_doc() -> None:
    store = FakeStore()
    states = InMemoryDocumentStateStore()
    service = make_service(store=store, states=states)

    service.index_result(make_result(doc_id="doc_old", source="manual.txt", text="Old content."))
    outcome = service.index_result(
        make_result(
            doc_id="doc_new",
            source="manual.txt",
            sha256=SHA_B,
            text="New content.",
        )
    )

    assert outcome.deleted_existing is True
    assert store.deleted == ["doc_old"]
    assert states.get("doc_old") is None
    active = states.get_by_source("manual.txt")
    assert active is not None
    assert active.doc_id == "doc_new"
    assert {point.payload["doc_id"] for point in store.points.values()} == {"doc_new"}


def test_embedding_failure_marks_job_failed_and_preserves_store() -> None:
    dense = FakeDenseEmbedder(fail=True)
    tracker = RecordingJobTracker()
    store = FakeStore()
    service = make_service(store=store, dense=dense, tracker=tracker)

    with pytest.raises(RuntimeError, match="dense failed"):
        service.index_result(make_result())

    job = tracker.get_job(tracker.created_job_ids[0])
    assert job.state is JobState.FAILED
    assert job.error is not None and "dense failed" in job.error
    assert tracker.transitions[-1] is JobState.FAILED
    assert store.points == {}


def test_empty_ingestion_result_fails_cleanly() -> None:
    tracker = RecordingJobTracker()
    service = make_service(tracker=tracker)

    with pytest.raises(IndexingError, match="No chunks"):
        service.index_result(make_result(blocks=[]))

    assert tracker.transitions[-1] is JobState.FAILED


def test_remove_document_deletes_points_and_state() -> None:
    store = FakeStore()
    states = InMemoryDocumentStateStore()
    service = make_service(store=store, states=states)
    service.index_result(make_result())

    removed = service.remove_document("doc_test")

    assert removed == 1
    assert store.points == {}
    assert states.get("doc_test") is None
    assert store.deleted == ["doc_test"]


def test_embed_query_delegates_to_both_backends() -> None:
    dense = FakeDenseEmbedder()
    sparse = FakeSparseEmbedder()
    service = make_service(dense=dense, sparse=sparse)

    dense_vector, sparse_vector = service.embed_query("exact identifier")

    assert dense.queries == ["exact identifier"]
    assert sparse.queries == ["exact identifier"]
    assert dense_vector == [1.0, 0.0]
    assert sparse_vector.indices == [99]


def test_index_source_parses_twice_and_reindexes_same_source(tmp_path: Path) -> None:
    source = tmp_path / "manual.txt"
    source.write_text("Hybrid retrieval combines dense and sparse search.", encoding="utf-8")
    store = FakeStore()
    tracker = RecordingJobTracker()
    ingestion = IngestionService(
        settings=IngestionSettings(ocr_enabled=False),
        registry=InMemoryDocumentRegistry(),
    )
    service = make_service(store=store, tracker=tracker, ingestion=ingestion)

    first = service.index_source(source, doc_title="Manual")
    second = service.index_source(source, doc_title="Manual")

    assert first.status == "indexed"
    assert second.status == "reindexed"
    assert second.deleted_existing is False
    assert store.upsert_calls == 2
    assert tracker.transitions.count(JobState.DONE) == 2


def test_index_source_with_ingestion_dedup_enabled_reports_duplicate(
    tmp_path: Path,
) -> None:
    source = tmp_path / "manual.txt"
    source.write_text("Hybrid retrieval content.", encoding="utf-8")
    ingestion = IngestionService(
        settings=IngestionSettings(ocr_enabled=False),
        registry=InMemoryDocumentRegistry(),
    )
    service = make_service(ingestion=ingestion)

    service.index_source(source, doc_title="Manual", deduplicate=True)
    with pytest.raises(IndexingError, match="duplicate without blocks"):
        service.index_source(source, doc_title="Manual", deduplicate=True)
