"""Qdrant point construction and payload helpers."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from hybrid_rag.chunking.models import Chunk
from hybrid_rag.embedding.sparse import SparseVectorData

# Payload fields required on every indexed chunk.  These are the exact fields
# documented for Module 3; Qdrant payload indexes are created for doc_id,
# source_type, tags and created_at.
PAYLOAD_FIELDS = (
    "doc_id",
    "doc_title",
    "page_start",
    "heading_path",
    "text",
    "source_type",
    "tags",
    "created_at",
    "chunk_index",
)

_SOURCE_TYPE_BY_MIME = {
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "text/markdown": "markdown",
    "text/x-markdown": "markdown",
    "text/html": "html",
    "application/xhtml+xml": "html",
    "text/plain": "text",
}


@dataclass(frozen=True, slots=True)
class VectorPoint:
    """Backend-independent representation of one chunk to index."""

    point_id: str
    dense: list[float]
    sparse: SparseVectorData
    payload: dict[str, Any]


def source_type_from_mime(mime_type: str) -> str:
    """Map a canonical MIME type to a short payload ``source_type`` value."""

    normalized = mime_type.strip().lower()
    if not normalized:
        return "unknown"
    if normalized in _SOURCE_TYPE_BY_MIME:
        return _SOURCE_TYPE_BY_MIME[normalized]
    if "/" in normalized:
        return normalized.split("/", 1)[1] or normalized
    return normalized


def point_id_for_chunk(chunk_id: str) -> str:
    """Return a Qdrant-compatible point ID for ``chunk_id``.

    Module 2 emits deterministic UUID chunk ids, so those are used verbatim.
    Legacy/arbitrary chunk ids are mapped deterministically to a UUID5.
    """

    try:
        return str(uuid.UUID(chunk_id))
    except (ValueError, AttributeError, TypeError):
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"hybrid-rag:chunk-id:{chunk_id}"))


def build_payload(
    chunk: Chunk,
    *,
    source_type: str,
    tags: Sequence[str] = (),
    created_at: datetime,
) -> dict[str, Any]:
    """Build the Qdrant payload for one chunk.

    The required Module 3 fields come first.  Module 2 metadata that is
    needed by later modules is added when present: ``source`` for citation
    filenames, and ``chunk_role``/``parent_id`` for parent-child expansion.
    """

    created_utc = _as_utc(created_at)
    payload: dict[str, Any] = {
        "doc_id": chunk.doc_id,
        "doc_title": chunk.doc_title,
        "page_start": chunk.page_start,
        "heading_path": list(chunk.heading_path),
        "text": chunk.text,
        "source_type": source_type,
        "tags": [str(tag) for tag in tags],
        "created_at": created_utc.isoformat(),
        "chunk_index": chunk.chunk_index,
    }

    source = chunk.metadata.get("source")
    if isinstance(source, str) and source.strip():
        payload["source"] = source
    role = chunk.metadata.get("chunk_role")
    if role in ("chunk", "parent", "child"):
        payload["chunk_role"] = role
    if chunk.parent_id:
        payload["parent_id"] = chunk.parent_id
    parent_index = chunk.metadata.get("parent_chunk_index")
    if isinstance(parent_index, int) and not isinstance(parent_index, bool):
        payload["parent_chunk_index"] = parent_index
    return payload


def build_vector_point(
    chunk: Chunk,
    dense_vector: Sequence[float],
    sparse_vector: SparseVectorData,
    *,
    source_type: str,
    tags: Sequence[str] = (),
    created_at: datetime,
) -> VectorPoint:
    """Combine a chunk, both representations and its payload into a point."""

    return VectorPoint(
        point_id=point_id_for_chunk(chunk.chunk_id),
        dense=[float(value) for value in dense_vector],
        sparse=sparse_vector,
        payload=build_payload(
            chunk,
            source_type=source_type,
            tags=tags,
            created_at=created_at,
        ),
    )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
