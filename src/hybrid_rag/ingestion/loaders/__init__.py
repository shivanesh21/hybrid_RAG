"""Loader registry."""

from __future__ import annotations

from hybrid_rag.ingestion.config import IngestionSettings
from hybrid_rag.ingestion.formats import DocumentFormat
from hybrid_rag.ingestion.loaders.base import BaseLoader
from hybrid_rag.ingestion.loaders.docx import DocxLoader
from hybrid_rag.ingestion.loaders.html import HTMLLoader
from hybrid_rag.ingestion.loaders.markdown import MarkdownLoader
from hybrid_rag.ingestion.loaders.pdf import PDFLoader
from hybrid_rag.ingestion.loaders.text import TextLoader

_LOADER_CLASSES: dict[DocumentFormat, type[BaseLoader]] = {
    DocumentFormat.PDF: PDFLoader,
    DocumentFormat.DOCX: DocxLoader,
    DocumentFormat.MARKDOWN: MarkdownLoader,
    DocumentFormat.TEXT: TextLoader,
    DocumentFormat.HTML: HTMLLoader,
}


def create_loader(
    format: DocumentFormat,
    doc_id: str,
    settings: IngestionSettings | None = None,
) -> BaseLoader:
    try:
        loader_class = _LOADER_CLASSES[format]
    except KeyError as exc:  # pragma: no cover - enum is exhaustive
        raise ValueError(f"No loader registered for {format!r}") from exc
    return loader_class(doc_id=doc_id, settings=settings)


__all__ = [
    "BaseLoader",
    "DocxLoader",
    "HTMLLoader",
    "MarkdownLoader",
    "PDFLoader",
    "TextLoader",
    "create_loader",
]
