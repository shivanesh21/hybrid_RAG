"""Domain errors raised by the ingestion pipeline."""

from __future__ import annotations


class IngestionError(Exception):
    """Base class for all ingestion failures."""


class UnsupportedDocumentError(IngestionError):
    """The file type is not supported."""


class MimeValidationError(IngestionError):
    """The declared MIME type does not match the file contents or extension."""


class DocumentTooLargeError(IngestionError):
    """The document exceeds the configured size limit."""


class EncryptedDocumentError(IngestionError):
    """The PDF is password protected or encrypted."""


class DocumentParseError(IngestionError):
    """A loader could not parse the document."""


class URLFetchError(IngestionError):
    """A remote document could not be downloaded safely."""
