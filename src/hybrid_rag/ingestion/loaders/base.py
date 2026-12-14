"""Loader interface and shared post-processing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

from hybrid_rag.ingestion.config import IngestionSettings
from hybrid_rag.ingestion.formats import DocumentFormat
from hybrid_rag.ingestion.models import RawBlock
from hybrid_rag.ingestion.normalization import normalize_block_text


class BaseLoader(ABC):
    """Load one document into normalized :class:`RawBlock` objects.

    Subclasses implement :meth:`_load`; the public :meth:`load` method applies
    type-aware normalization and filters empty blocks so every loader has the
    same output guarantees.
    """

    format: ClassVar[DocumentFormat]

    def __init__(
        self,
        doc_id: str,
        settings: IngestionSettings | None = None,
    ) -> None:
        self.doc_id = doc_id
        self.settings = settings or IngestionSettings()
        self.warnings: list[str] = []
        self._page_count = 0

    @property
    def page_count(self) -> int:
        """Number of source pages; non-paginated formats report 1 when non-empty."""

        return self._page_count

    def load(self, path: str | Path) -> list[RawBlock]:
        self.warnings = []
        self._page_count = 0
        blocks = self._load(Path(path))

        cleaned: list[RawBlock] = []
        for block in blocks:
            text = normalize_block_text(block.block_type, block.text)
            if not text:
                continue
            cleaned.append(block.model_copy(update={"text": text}))

        if cleaned:
            self._page_count = max(self._page_count, max(block.page for block in cleaned))
        return cleaned

    @abstractmethod
    def _load(self, path: Path) -> list[RawBlock]:
        """Parse *path*.  Implementations may set ``_page_count``."""

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)
