"""Supported document formats, MIME validation and content sniffing."""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from urllib.parse import unquote, urlparse

from hybrid_rag.ingestion.errors import MimeValidationError, UnsupportedDocumentError


class DocumentFormat(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    MARKDOWN = "markdown"
    TEXT = "text"
    HTML = "html"


MIME_TYPES: dict[DocumentFormat, str] = {
    DocumentFormat.PDF: "application/pdf",
    DocumentFormat.DOCX: (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ),
    DocumentFormat.MARKDOWN: "text/markdown",
    DocumentFormat.TEXT: "text/plain",
    DocumentFormat.HTML: "text/html",
}

EXTENSION_TO_FORMAT: dict[str, DocumentFormat] = {
    ".pdf": DocumentFormat.PDF,
    ".docx": DocumentFormat.DOCX,
    ".md": DocumentFormat.MARKDOWN,
    ".markdown": DocumentFormat.MARKDOWN,
    ".mdown": DocumentFormat.MARKDOWN,
    ".mkd": DocumentFormat.MARKDOWN,
    ".txt": DocumentFormat.TEXT,
    ".text": DocumentFormat.TEXT,
    ".log": DocumentFormat.TEXT,
    ".html": DocumentFormat.HTML,
    ".htm": DocumentFormat.HTML,
    ".xhtml": DocumentFormat.HTML,
}

MIME_ALIASES: dict[str, DocumentFormat] = {
    "application/pdf": DocumentFormat.PDF,
    "application/x-pdf": DocumentFormat.PDF,
    "application/acrobat": DocumentFormat.PDF,
    "text/pdf": DocumentFormat.PDF,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": (
        DocumentFormat.DOCX
    ),
    "application/docx": DocumentFormat.DOCX,
    "text/markdown": DocumentFormat.MARKDOWN,
    "text/x-markdown": DocumentFormat.MARKDOWN,
    "text/md": DocumentFormat.MARKDOWN,
    "text/plain": DocumentFormat.TEXT,
    "text/txt": DocumentFormat.TEXT,
    "text/html": DocumentFormat.HTML,
    "application/xhtml+xml": DocumentFormat.HTML,
    "application/html": DocumentFormat.HTML,
}

_GENERIC_MIME_TYPES = {
    "",
    "application/octet-stream",
    "binary/octet-stream",
    "application/unknown",
    "unknown/unknown",
}

_TEXT_FORMATS = {DocumentFormat.MARKDOWN, DocumentFormat.TEXT, DocumentFormat.HTML}

_HTML_START_RE = re.compile(
    r"""(?isx)
    ^\s*
    (?:<\?xml[^>]*\?>\s*)?
    (?:
        <!doctype\s+html
        | <html\b
        | <head\b
        | <body\b
        | <meta\b
        | <title\b
        | <main\b
        | <article\b
        | <div\b
        | <p\b
    )
    """
)

_OLD_OFFICE_MAGIC = bytes.fromhex("D0CF11E0A1B11AE1")


@dataclass(frozen=True, slots=True)
class ResolvedFormat:
    """The validated format of a document."""

    format: DocumentFormat
    mime_type: str
    extension: str
    sniffed: DocumentFormat | None = None

    @property
    def kind(self) -> DocumentFormat:
        return self.format


def normalize_mime(value: str | None) -> str | None:
    """Return a lowercase MIME type without parameters, or ``None`` if generic."""

    if not value:
        return None
    mime = value.split(";", 1)[0].strip().lower()
    if mime in _GENERIC_MIME_TYPES:
        return None
    return mime


def _filename_from_source(path: Path, source_name: str | None) -> str:
    if source_name:
        if source_name.startswith(("http://", "https://")):
            return unquote(Path(urlparse(source_name).path).name)
        return Path(source_name).name
    return path.name


def _sample(path: Path, size: int = 8192) -> bytes:
    try:
        with path.open("rb") as handle:
            return handle.read(size)
    except OSError as exc:  # pragma: no cover - service validates existence first
        raise MimeValidationError(f"Cannot read {path}: {exc}") from exc


def _is_docx_zip(path: Path) -> bool:
    if not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
    except (OSError, zipfile.BadZipFile):
        return False
    return "word/document.xml" in names and "[Content_Types].xml" in names


def _looks_like_text(sample: bytes) -> bool:
    if sample.startswith((b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf")):
        return True
    if b"\x00" in sample:
        return False
    try:
        text = sample.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = sample.decode("cp1252")
        except UnicodeDecodeError:
            return False
    if not text:
        return True
    control = sum(1 for char in text if ord(char) < 32 and char not in {"\n", "\r", "\t", "\f"})
    return control / max(len(text), 1) < 0.02


def sniff_format(path: Path) -> DocumentFormat | None:
    """Infer a format from the first bytes of a file.

    This intentionally does not use libmagic, keeping deployment free of a
    system dependency.  It is strict for binary formats and permissive for
    text, which is enough to catch extension/MIME spoofing.
    """

    head = _sample(path)
    if not head:
        return None

    # PDF readers allow a small amount of junk before the %PDF- header.
    if b"%PDF-" in head[:1024]:
        return DocumentFormat.PDF

    if head.startswith(_OLD_OFFICE_MAGIC):
        raise UnsupportedDocumentError(
            "Legacy .doc files are not supported; save the document as .docx first."
        )

    if head.startswith(b"PK\x03\x04") and _is_docx_zip(path):
        return DocumentFormat.DOCX

    if _HTML_START_RE.search(head.decode("utf-8", errors="ignore")):
        return DocumentFormat.HTML

    if _looks_like_text(head):
        return DocumentFormat.TEXT

    return None


def _declared_format(mime: str | None) -> DocumentFormat | None:
    if mime is None:
        return None
    if mime == "application/msword":
        raise UnsupportedDocumentError(
            "Legacy .doc files are not supported; save the document as .docx first."
        )
    if mime.startswith("image/") or mime.startswith("video/") or mime.startswith("audio/"):
        raise UnsupportedDocumentError(f"Unsupported document MIME type: {mime}")
    if mime in MIME_ALIASES:
        return MIME_ALIASES[mime]
    if mime.startswith("text/"):
        # Unknown text/* types are treated as plain text rather than rejected.
        return DocumentFormat.TEXT
    raise UnsupportedDocumentError(f"Unsupported document MIME type: {mime}")


def resolve_document_format(
    path: Path,
    *,
    declared_mime_type: str | None = None,
    source_name: str | None = None,
) -> ResolvedFormat:
    """Validate extension, declared MIME type and file signature together.

    Rules:
    * Binary formats (PDF/DOCX) must have a matching file signature.
    * A known extension wins over a generic/absent Content-Type.
    * A known extension and a conflicting declared MIME type are rejected.
    * Text formats are treated as a compatible family (a Markdown file served
      as ``text/plain`` is still parsed as Markdown).
    * With no usable extension, the declared MIME type or content sniffing
      selects the loader.
    """

    path = Path(path)
    filename = _filename_from_source(path, source_name)
    extension = Path(filename).suffix.lower()
    ext_format = EXTENSION_TO_FORMAT.get(extension)
    declared_mime = normalize_mime(declared_mime_type)
    declared_format = _declared_format(declared_mime)
    sniffed = sniff_format(path)

    if ext_format and declared_format:
        if {ext_format, declared_format} <= _TEXT_FORMATS:
            selected = ext_format
        elif ext_format != declared_format:
            raise MimeValidationError(
                f"Declared MIME type {declared_mime!r} does not match " f"extension {extension!r}."
            )
        else:
            selected = ext_format
    elif ext_format:
        selected = ext_format
    elif declared_format:
        selected = declared_format
    elif sniffed:
        selected = sniffed
    else:
        label = extension or "unknown file"
        raise UnsupportedDocumentError(
            f"Cannot determine a supported document format for {label}. "
            "Supported formats: PDF, DOCX, Markdown, TXT, HTML."
        )

    # Verify binary content, even when the extension or header claims a type.
    if selected is DocumentFormat.PDF:
        if sniffed is not DocumentFormat.PDF:
            raise MimeValidationError("File is not a valid PDF (missing %PDF- signature).")
    elif selected is DocumentFormat.DOCX:
        if sniffed is not DocumentFormat.DOCX:
            raise MimeValidationError(
                "File is not a valid DOCX package (missing word/document.xml)."
            )
    elif sniffed in {DocumentFormat.PDF, DocumentFormat.DOCX}:
        raise MimeValidationError(
            f"File contents look like {sniffed.value.upper()}, not {selected.value}."
        )
    elif selected in _TEXT_FORMATS and sniffed is None and _sample(path):
        raise MimeValidationError(
            "File does not look like readable text (binary or unsupported encoding)."
        )

    canonical_extension = extension if extension in EXTENSION_TO_FORMAT else ""
    if not canonical_extension:
        canonical_extension = {
            DocumentFormat.PDF: ".pdf",
            DocumentFormat.DOCX: ".docx",
            DocumentFormat.MARKDOWN: ".md",
            DocumentFormat.TEXT: ".txt",
            DocumentFormat.HTML: ".html",
        }[selected]

    return ResolvedFormat(
        format=selected,
        mime_type=MIME_TYPES[selected],
        extension=canonical_extension,
        sniffed=sniffed,
    )
