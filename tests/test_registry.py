from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from hybrid_rag.ingestion.registry import (
    DocumentRecord,
    InMemoryDocumentRegistry,
    SQLiteDocumentRegistry,
)


def _record(sha: str = "a" * 64, doc_id: str = "doc_one") -> DocumentRecord:
    return DocumentRecord(
        doc_id=doc_id,
        sha256=sha,
        source="/tmp/file.pdf",
        mime_type="application/pdf",
        size_bytes=42,
        page_count=3,
        created_at=datetime.now(UTC),
    )


def test_in_memory_registry_rejects_duplicate_hash() -> None:
    registry = InMemoryDocumentRegistry()
    assert registry.get_by_hash("a" * 64) is None
    assert registry.add(_record())
    assert not registry.add(_record(doc_id="doc_two"))
    assert registry.get_by_hash("a" * 64).doc_id == "doc_one"  # type: ignore[union-attr]
    registry.close()


def test_sqlite_registry_persists_across_connections(tmp_path: Path) -> None:
    path = tmp_path / "registry.db"
    with SQLiteDocumentRegistry(path) as registry:
        assert registry.add(_record())

    with SQLiteDocumentRegistry(path) as registry:
        stored = registry.get_by_hash("a" * 64)
        assert stored is not None
        assert stored.page_count == 3
        assert stored.to_info().mime_type == "application/pdf"
        assert not registry.add(_record(doc_id="other"))


def test_sqlite_registry_creates_parent_directory(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "deep" / "registry.db"
    with SQLiteDocumentRegistry(path) as registry:
        assert registry.add(_record())
    assert path.exists()
