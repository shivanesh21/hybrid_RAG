"""Document registry used for content-hash deduplication.

The SQLite implementation is intentionally small so Module 1 can run without
PostgreSQL.  The protocol keeps the ingestion service independent from the
store; a SQLAlchemy/PostgreSQL implementation can replace it later without
touching the loaders.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from hybrid_rag.ingestion.models import DocumentInfo


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    doc_id: str
    sha256: str
    source: str
    mime_type: str
    size_bytes: int
    page_count: int
    created_at: datetime

    def to_info(self) -> DocumentInfo:
        return DocumentInfo(
            doc_id=self.doc_id,
            sha256=self.sha256,
            source=self.source,
            mime_type=self.mime_type,
            size_bytes=self.size_bytes,
            page_count=self.page_count,
            created_at=self.created_at,
        )


@runtime_checkable
class DocumentRegistry(Protocol):
    def get_by_hash(self, sha256: str) -> DocumentRecord | None: ...

    def get(self, doc_id: str) -> DocumentRecord | None: ...

    def list(self) -> list[DocumentRecord]: ...

    def add(self, record: DocumentRecord) -> bool:
        """Insert a record, returning ``False`` if its hash already exists."""

    def delete(self, doc_id: str) -> bool: ...

    def close(self) -> None: ...


class InMemoryDocumentRegistry:
    """Thread-safe registry for tests and short-lived processes."""

    def __init__(self) -> None:
        self._records: dict[str, DocumentRecord] = {}
        self._lock = threading.RLock()

    def get_by_hash(self, sha256: str) -> DocumentRecord | None:
        with self._lock:
            return self._records.get(sha256)

    def get(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            for record in self._records.values():
                if record.doc_id == doc_id:
                    return record
            return None

    def list(self) -> list[DocumentRecord]:
        with self._lock:
            records = list(self._records.values())
        return sorted(records, key=lambda record: (record.created_at, record.doc_id), reverse=True)

    def add(self, record: DocumentRecord) -> bool:
        with self._lock:
            if record.sha256 in self._records:
                return False
            self._records[record.sha256] = record
            return True

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            for sha256, record in list(self._records.items()):
                if record.doc_id == doc_id:
                    del self._records[sha256]
                    return True
            return False

    def close(self) -> None:
        with self._lock:
            self._records.clear()


class SQLiteDocumentRegistry:
    """Persistent content-hash registry backed by SQLite."""

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS documents (
        sha256 TEXT PRIMARY KEY,
        doc_id TEXT NOT NULL UNIQUE,
        source TEXT NOT NULL,
        mime_type TEXT NOT NULL,
        size_bytes INTEGER NOT NULL,
        page_count INTEGER NOT NULL,
        created_at TEXT NOT NULL
    );
    """

    def __init__(self, path: str | Path = "data/ingestion.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            self.path,
            check_same_thread=False,
            timeout=30.0,
        )
        with self._lock, self._connection:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA busy_timeout=30000")
            self._connection.execute(self._SCHEMA)

    def get_by_hash(self, sha256: str) -> DocumentRecord | None:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT doc_id, sha256, source, mime_type, size_bytes, page_count, created_at
                FROM documents
                WHERE sha256 = ?
                """,
                (sha256,),
            ).fetchone()
        return _record_from_row(row) if row is not None else None

    def get(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT doc_id, sha256, source, mime_type, size_bytes, page_count, created_at
                FROM documents
                WHERE doc_id = ?
                """,
                (doc_id,),
            ).fetchone()
        return _record_from_row(row) if row is not None else None

    def list(self) -> list[DocumentRecord]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT doc_id, sha256, source, mime_type, size_bytes, page_count, created_at
                FROM documents
                ORDER BY created_at DESC, doc_id ASC
                """
            ).fetchall()
        return [_record_from_row(row) for row in rows]

    def add(self, record: DocumentRecord) -> bool:
        created_at = record.created_at
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=UTC)
        with self._lock, self._connection:
            try:
                self._connection.execute(
                    """
                    INSERT INTO documents
                        (sha256, doc_id, source, mime_type, size_bytes, page_count, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.sha256,
                        record.doc_id,
                        record.source,
                        record.mime_type,
                        record.size_bytes,
                        record.page_count,
                        created_at.isoformat(),
                    ),
                )
            except sqlite3.IntegrityError:
                return False
        return True

    def delete(self, doc_id: str) -> bool:
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "DELETE FROM documents WHERE doc_id = ?",
                (doc_id,),
            )
        return cursor.rowcount > 0

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> SQLiteDocumentRegistry:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _record_from_row(row: tuple[object, ...]) -> DocumentRecord:
    return DocumentRecord(
        doc_id=str(row[0]),
        sha256=str(row[1]),
        source=str(row[2]),
        mime_type=str(row[3]),
        size_bytes=int(row[4]),  # type: ignore[call-overload]
        page_count=int(row[5]),  # type: ignore[call-overload]
        created_at=datetime.fromisoformat(str(row[6])),
    )
