"""Document ingestion: validation, parsing, normalization and deduplication."""

from hybrid_rag.ingestion.config import IngestionSettings
from hybrid_rag.ingestion.errors import (
    DocumentParseError,
    DocumentTooLargeError,
    EncryptedDocumentError,
    IngestionError,
    MimeValidationError,
    UnsupportedDocumentError,
    URLFetchError,
)
from hybrid_rag.ingestion.models import BlockType, DocumentInfo, IngestionResult, RawBlock
from hybrid_rag.ingestion.registry import (
    DocumentRecord,
    DocumentRegistry,
    InMemoryDocumentRegistry,
    SQLiteDocumentRegistry,
)
from hybrid_rag.ingestion.service import IngestionService

__all__ = [
    "BlockType",
    "DocumentInfo",
    "DocumentParseError",
    "DocumentRecord",
    "DocumentRegistry",
    "DocumentTooLargeError",
    "EncryptedDocumentError",
    "InMemoryDocumentRegistry",
    "IngestionError",
    "IngestionResult",
    "IngestionService",
    "IngestionSettings",
    "MimeValidationError",
    "RawBlock",
    "SQLiteDocumentRegistry",
    "URLFetchError",
    "UnsupportedDocumentError",
]
