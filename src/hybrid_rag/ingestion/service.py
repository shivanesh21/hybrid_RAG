"""High-level ingestion orchestration: validate, deduplicate, parse, record."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

from hybrid_rag.ingestion.config import IngestionSettings
from hybrid_rag.ingestion.errors import DocumentParseError, IngestionError
from hybrid_rag.ingestion.hashing import doc_id_from_hash, sha256_file
from hybrid_rag.ingestion.loaders import create_loader
from hybrid_rag.ingestion.models import DocumentInfo, IngestionResult
from hybrid_rag.ingestion.registry import (
    DocumentRecord,
    DocumentRegistry,
    SQLiteDocumentRegistry,
)
from hybrid_rag.ingestion.url import URLFetcher
from hybrid_rag.ingestion.validation import FileValidator

_URL_RE = re.compile(r"^https?://", re.IGNORECASE)


class IngestionService:
    """Entry point for ingesting local files and URLs.

    Example::

        service = IngestionService()
        result = service.ingest_path("manual.pdf")
        for block in result.blocks:
            print(block.page, block.block_type, block.text[:80])
    """

    def __init__(
        self,
        settings: IngestionSettings | None = None,
        registry: DocumentRegistry | None = None,
        fetcher: URLFetcher | None = None,
    ) -> None:
        self.settings = settings or IngestionSettings()
        self._owns_registry = registry is None
        self.registry: DocumentRegistry = registry or SQLiteDocumentRegistry(
            self.settings.registry_path
        )
        self.validator = FileValidator(self.settings)
        self.fetcher = fetcher or URLFetcher(self.settings)

    def ingest(
        self,
        source: str | Path,
        *,
        declared_mime_type: str | None = None,
        deduplicate: bool = True,
        source_name: str | None = None,
        source_label: str | None = None,
    ) -> IngestionResult:
        """Ingest a path or URL, detected from the string prefix.

        ``deduplicate=False`` allows the content to be parsed again even when
        the registry already contains its SHA-256.  The indexing pipeline uses
        this so it can detect changed content itself and re-embed a document.

        ``source_name`` overrides the filename used for extension/MIME
        validation, and ``source_label`` records a caller-facing source (for
        example the original filename of an uploaded temporary file).
        """

        if isinstance(source, str) and _URL_RE.match(source):
            return self.ingest_url(
                source,
                declared_mime_type=declared_mime_type,
                deduplicate=deduplicate,
            )
        return self.ingest_path(
            source,
            declared_mime_type=declared_mime_type,
            deduplicate=deduplicate,
            source_name=source_name,
            source_label=source_label,
        )

    def ingest_path(
        self,
        path: str | Path,
        *,
        declared_mime_type: str | None = None,
        source_name: str | None = None,
        deduplicate: bool = True,
        source_label: str | None = None,
    ) -> IngestionResult:
        return self._ingest_path(
            path,
            source=source_label,
            declared_mime_type=declared_mime_type,
            source_name=source_name,
            deduplicate=deduplicate,
        )

    def ingest_url(
        self,
        url: str,
        *,
        filename: str | None = None,
        declared_mime_type: str | None = None,
        deduplicate: bool = True,
    ) -> IngestionResult:
        resource = self.fetcher.fetch(url, filename=filename)
        try:
            return self._ingest_path(
                resource.path,
                source=resource.final_url,
                declared_mime_type=declared_mime_type or resource.content_type,
                source_name=filename or resource.filename,
                deduplicate=deduplicate,
            )
        finally:
            resource.path.unlink(missing_ok=True)

    def _ingest_path(
        self,
        path: str | Path,
        *,
        source: str | None,
        declared_mime_type: str | None,
        source_name: str | None,
        deduplicate: bool = True,
    ) -> IngestionResult:
        validated = self.validator.validate(
            path,
            declared_mime_type=declared_mime_type,
            source_name=source_name,
        )
        digest = sha256_file(validated.path)
        existing = self.registry.get_by_hash(digest) if deduplicate else None
        if existing is not None:
            return self._duplicate_result(existing)

        doc_id = doc_id_from_hash(digest)
        loader = create_loader(validated.format.format, doc_id, self.settings)
        try:
            blocks = loader.load(validated.path)
        except IngestionError:
            raise
        except Exception as exc:
            raise DocumentParseError(
                f"Failed to parse {source_name or validated.path.name}: {exc}"
            ) from exc

        record = DocumentRecord(
            doc_id=doc_id,
            sha256=digest,
            source=source or str(validated.path),
            mime_type=validated.format.mime_type,
            size_bytes=validated.size_bytes,
            page_count=loader.page_count,
            created_at=datetime.now(UTC),
        )
        if not self.registry.add(record) and deduplicate:
            raced = self.registry.get_by_hash(digest)
            if raced is None:  # pragma: no cover - extremely unlikely id collision
                raise IngestionError("Document registry rejected the record for an unknown reason.")
            return self._duplicate_result(raced)

        return IngestionResult(
            status="indexed",
            document=record.to_info(),
            blocks=blocks,
            warnings=loader.warnings,
        )

    @staticmethod
    def _duplicate_result(record: DocumentRecord) -> IngestionResult:
        info: DocumentInfo = record.to_info()
        return IngestionResult(
            status="duplicate",
            document=info,
            blocks=[],
            warnings=[
                f"Identical content was already ingested as {record.doc_id}; parsing was skipped."
            ],
            duplicate_of=record.doc_id,
        )

    def close(self) -> None:
        if self._owns_registry:
            self.registry.close()

    def __enter__(self) -> IngestionService:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
