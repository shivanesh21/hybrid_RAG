"""File validation helpers used before parsing."""

from __future__ import annotations

import mimetypes
from dataclasses import dataclass
from pathlib import Path

from hybrid_rag.ingestion.config import IngestionSettings
from hybrid_rag.ingestion.errors import DocumentTooLargeError, IngestionError
from hybrid_rag.ingestion.formats import ResolvedFormat, resolve_document_format


@dataclass(frozen=True, slots=True)
class ValidatedDocument:
    path: Path
    size_bytes: int
    format: ResolvedFormat


class FileValidator:
    """Validate existence, type, MIME/signature agreement and size."""

    def __init__(self, settings: IngestionSettings | None = None) -> None:
        self.settings = settings or IngestionSettings()

    def validate(
        self,
        path: str | Path,
        *,
        declared_mime_type: str | None = None,
        source_name: str | None = None,
    ) -> ValidatedDocument:
        file_path = Path(path).expanduser()
        if not file_path.exists():
            raise IngestionError(f"File does not exist: {file_path}")
        if not file_path.is_file():
            raise IngestionError(f"Not a regular file: {file_path}")

        size = file_path.stat().st_size
        self.ensure_size(size, file_path)

        declared = declared_mime_type
        if declared is None:
            guessed, _ = mimetypes.guess_type(source_name or file_path.name)
            declared = guessed

        resolved = resolve_document_format(
            file_path,
            declared_mime_type=declared,
            source_name=source_name,
        )
        return ValidatedDocument(path=file_path.resolve(), size_bytes=size, format=resolved)

    def ensure_size(self, size_bytes: int, path: Path | None = None) -> None:
        limit = self.settings.max_file_size_bytes
        if size_bytes > limit:
            label = f" for {path.name}" if path else ""
            raise DocumentTooLargeError(
                f"Document{label} is {size_bytes / (1024 * 1024):.1f} MB, "
                f"exceeding the {limit / (1024 * 1024):.0f} MB limit."
            )
