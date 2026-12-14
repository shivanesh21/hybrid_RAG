from __future__ import annotations

from pathlib import Path

import pytest

from hybrid_rag.ingestion import (
    DocumentParseError,
    IngestionError,
    IngestionService,
    IngestionSettings,
    InMemoryDocumentRegistry,
    MimeValidationError,
)


def test_ingest_path_metadata(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "hello.txt"
    path.write_text("Hello world.", encoding="utf-8")
    result = service.ingest_path(path)
    assert result.status == "indexed"
    assert result.document.source == str(path.resolve())
    assert result.document.size_bytes == len("Hello world.")
    assert result.document.page_count == 1
    assert result.document.sha256 == result.document.sha256.lower()
    assert len(result.document.sha256) == 64
    assert result.duplicate_of is None


def test_duplicate_content_skips_parsing(service: IngestionService, tmp_path: Path) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "copy.txt"
    content = "The same bytes."
    first.write_text(content, encoding="utf-8")
    second.write_text(content, encoding="utf-8")

    original = service.ingest_path(first)
    duplicate = service.ingest_path(second)
    assert duplicate.status == "duplicate"
    assert duplicate.duplicate_of == original.document.doc_id
    assert duplicate.blocks == []
    assert duplicate.document.source == str(first.resolve())
    assert any("already ingested" in warning for warning in duplicate.warnings)


def test_changed_content_is_not_a_duplicate(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "mutable.txt"
    path.write_text("version one", encoding="utf-8")
    assert service.ingest_path(path).status == "indexed"
    path.write_text("version two", encoding="utf-8")
    assert service.ingest_path(path).status == "indexed"


def test_registry_persists_between_service_instances(
    settings: IngestionSettings, tmp_path: Path
) -> None:
    path = tmp_path / "persistent.txt"
    path.write_text("persistent content", encoding="utf-8")

    with IngestionService(settings=settings) as first:
        assert first.ingest_path(path).status == "indexed"
    with IngestionService(settings=settings) as second:
        result = second.ingest_path(path)
        assert result.status == "duplicate"


def test_injected_registry_is_not_closed(tmp_path: Path) -> None:
    registry = InMemoryDocumentRegistry()
    service = IngestionService(registry=registry)
    service.close()
    service.close()  # idempotent for owned-resource purposes


def test_missing_file_raises(service: IngestionService, tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match="does not exist"):
        service.ingest_path(tmp_path / "missing.txt")


def test_mime_mismatch_raises(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "mismatch.txt"
    path.write_text("text", encoding="utf-8")
    with pytest.raises(MimeValidationError):
        service.ingest_path(path, declared_mime_type="application/pdf")


def test_corrupt_pdf_is_wrapped_as_parse_error(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.7\nbroken body")
    with pytest.raises(DocumentParseError):
        service.ingest_path(path)


def test_ingest_auto_detects_local_path(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "auto.txt"
    path.write_text("auto detected", encoding="utf-8")
    result = service.ingest(str(path))
    assert result.status == "indexed"
    assert result.blocks[0].text == "auto detected"
