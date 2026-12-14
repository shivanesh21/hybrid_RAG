from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from hybrid_rag.ingestion import (
    DocumentTooLargeError,
    IngestionSettings,
    MimeValidationError,
    UnsupportedDocumentError,
)
from hybrid_rag.ingestion.formats import DocumentFormat, resolve_document_format, sniff_format
from hybrid_rag.ingestion.validation import FileValidator


def test_resolve_pdf(tmp_path: Path) -> None:
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    resolved = resolve_document_format(path, declared_mime_type="application/pdf")
    assert resolved.format is DocumentFormat.PDF
    assert resolved.mime_type == "application/pdf"


def test_pdf_extension_without_signature_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "fake.pdf"
    path.write_text("not a PDF", encoding="utf-8")
    with pytest.raises(MimeValidationError, match="not a valid PDF"):
        resolve_document_format(path, declared_mime_type="application/pdf")


def test_docx_signature_is_checked(tmp_path: Path) -> None:
    path = tmp_path / "fake.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("hello.txt", "not a docx")
    with pytest.raises(MimeValidationError, match="not a valid DOCX"):
        resolve_document_format(path)


def test_text_extension_accepts_plain_or_markdown_mime(tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    path.write_text("# heading\n", encoding="utf-8")
    assert resolve_document_format(path, declared_mime_type="text/plain").format is (
        DocumentFormat.MARKDOWN
    )


def test_markdown_extension_rejects_binary_mime(tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    path.write_text("hello", encoding="utf-8")
    with pytest.raises(MimeValidationError):
        resolve_document_format(path, declared_mime_type="application/pdf")


def test_html_content_is_detected_without_extension(tmp_path: Path) -> None:
    path = tmp_path / "download"
    path.write_text("<!doctype html><html><body>hello</body></html>", encoding="utf-8")
    assert sniff_format(path) is DocumentFormat.HTML
    resolved = resolve_document_format(path, declared_mime_type="text/html")
    assert resolved.format is DocumentFormat.HTML


def test_unknown_extension_and_generic_mime_uses_sniffing(tmp_path: Path) -> None:
    path = tmp_path / "document"
    path.write_text("plain text", encoding="utf-8")
    resolved = resolve_document_format(path, declared_mime_type="application/octet-stream")
    assert resolved.format is DocumentFormat.TEXT


def test_unsupported_extension_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "image.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(UnsupportedDocumentError):
        resolve_document_format(path)


def test_legacy_doc_is_rejected_with_clear_message(tmp_path: Path) -> None:
    path = tmp_path / "old.doc"
    path.write_bytes(bytes.fromhex("D0CF11E0A1B11AE1") + b"rest")
    with pytest.raises(UnsupportedDocumentError, match="docx"):
        resolve_document_format(path)


def test_size_limit_is_enforced(tmp_path: Path) -> None:
    path = tmp_path / "big.txt"
    path.write_text("x" * 100, encoding="utf-8")
    validator = FileValidator(IngestionSettings(max_file_size_bytes=10))
    with pytest.raises(DocumentTooLargeError):
        validator.validate(path)


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="does not exist"):
        FileValidator().validate(tmp_path / "missing.txt")
