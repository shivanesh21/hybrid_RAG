from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta, timezone

from hybrid_rag.chunking.models import Chunk
from hybrid_rag.embedding.sparse import SparseVectorData
from hybrid_rag.indexing import (
    PAYLOAD_FIELDS,
    build_payload,
    build_vector_point,
    point_id_for_chunk,
    source_type_from_mime,
)


def make_chunk(**overrides: object) -> Chunk:
    values: dict[str, object] = {
        "chunk_id": str(uuid.uuid4()),
        "doc_id": "doc_abc",
        "doc_title": "Hybrid Retrieval",
        "page_start": 2,
        "page_end": 3,
        "heading_path": ["Chapter 1", "Indexing"],
        "text": "Dense and sparse retrieval.",
        "embed_text": "Chapter 1 > Indexing: Dense and sparse retrieval.",
        "token_count": 8,
        "chunk_index": 4,
        "metadata": {"source": "manual.pdf", "mime_type": "application/pdf"},
    }
    values.update(overrides)
    return Chunk.model_validate(values)


def test_payload_contains_exact_required_fields() -> None:
    chunk = make_chunk()
    created = datetime(2026, 1, 2, 3, 4, tzinfo=UTC)

    payload = build_payload(
        chunk,
        source_type="pdf",
        tags=["rag", "indexing"],
        created_at=created,
    )

    assert tuple(payload)[: len(PAYLOAD_FIELDS)] == PAYLOAD_FIELDS
    assert payload["source"] == "manual.pdf"
    assert payload["doc_id"] == "doc_abc"
    assert payload["doc_title"] == "Hybrid Retrieval"
    assert payload["page_start"] == 2
    assert payload["heading_path"] == ["Chapter 1", "Indexing"]
    assert payload["text"] == "Dense and sparse retrieval."
    assert payload["source_type"] == "pdf"
    assert payload["tags"] == ["rag", "indexing"]
    assert payload["created_at"] == "2026-01-02T03:04:00+00:00"
    assert payload["chunk_index"] == 4


def test_payload_normalizes_naive_and_offset_datetimes() -> None:
    chunk = make_chunk()
    naive = datetime(2026, 1, 2, 3, 4)
    offset = datetime(2026, 1, 2, 5, 4, tzinfo=timezone(timedelta(hours=2)))

    assert build_payload(chunk, source_type="text", created_at=naive)["created_at"] == (
        "2026-01-02T03:04:00+00:00"
    )
    assert build_payload(chunk, source_type="text", created_at=offset)["created_at"] == (
        "2026-01-02T03:04:00+00:00"
    )


def test_source_type_mapping() -> None:
    assert source_type_from_mime("application/pdf") == "pdf"
    assert source_type_from_mime("text/markdown") == "markdown"
    assert (
        source_type_from_mime(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        == "docx"
    )
    assert source_type_from_mime("text/html") == "html"
    assert source_type_from_mime("application/octet-stream") == "octet-stream"
    assert source_type_from_mime("") == "unknown"


def test_chunk_uuid_is_used_as_point_id_and_legacy_ids_are_stable() -> None:
    chunk_id = str(uuid.uuid4())
    assert point_id_for_chunk(chunk_id) == chunk_id
    legacy = "doc_abc-chunk-00000"
    assert point_id_for_chunk(legacy) == point_id_for_chunk(legacy)
    assert str(uuid.UUID(point_id_for_chunk(legacy))) == point_id_for_chunk(legacy)


def test_build_vector_point_combines_both_representations_and_payload() -> None:
    chunk = make_chunk()
    sparse = SparseVectorData(indices=[3, 9], values=[0.25, 0.75])

    point = build_vector_point(
        chunk,
        [0.1, 0.2, 0.3],
        sparse,
        source_type="pdf",
        tags=["one"],
        created_at=datetime(2026, 1, 2, tzinfo=UTC),
    )

    assert point.point_id == chunk.chunk_id
    assert point.dense == [0.1, 0.2, 0.3]
    assert point.sparse is sparse
    assert point.payload["doc_id"] == "doc_abc"
    assert point.payload["source_type"] == "pdf"
    assert point.payload["tags"] == ["one"]
