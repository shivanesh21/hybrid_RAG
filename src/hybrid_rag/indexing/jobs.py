"""Indexing job tracking and per-document hash state.

Two implementations are provided for each store:

* in-memory stores for unit tests and short-lived jobs;
* PostgreSQL stores (``psycopg`` v3) for durable production job tracking and
  content-hash change detection.
"""

from __future__ import annotations

import threading
import uuid
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from hybrid_rag.indexing.errors import InvalidJobTransitionError, JobNotFoundError
from hybrid_rag.indexing.models import (
    ALLOWED_TRANSITIONS,
    TERMINAL_JOB_STATES,
    DocumentIndexState,
    Job,
    JobState,
)

_JOB_COLUMNS = (
    "job_id, doc_id, source, sha256, state, error, "
    "created_at, updated_at, started_at, finished_at"
)


def _now() -> datetime:
    return datetime.now(UTC)


def _validate_transition(job: Job, new_state: JobState) -> None:
    if new_state not in ALLOWED_TRANSITIONS[job.state]:
        raise InvalidJobTransitionError(
            f"Cannot transition job {job.job_id} from {job.state.value} to {new_state.value}"
        )


def _apply_transition(
    job: Job,
    new_state: JobState,
    *,
    error: str | None,
    now: datetime,
) -> Job:
    _validate_transition(job, new_state)
    started_at = job.started_at or (now if new_state is not JobState.QUEUED else None)
    finished_at = now if new_state in TERMINAL_JOB_STATES else job.finished_at
    return job.model_copy(
        update={
            "state": new_state,
            "error": error if new_state is JobState.FAILED else None,
            "updated_at": now,
            "started_at": started_at,
            "finished_at": finished_at,
        }
    )


@runtime_checkable
class JobTracker(Protocol):
    def create_job(
        self,
        *,
        source: str,
        doc_id: str | None = None,
        sha256: str | None = None,
    ) -> Job: ...

    def update_job(
        self,
        job_id: str,
        *,
        doc_id: str | None = None,
        sha256: str | None = None,
    ) -> Job: ...

    def transition(
        self,
        job_id: str,
        state: JobState,
        *,
        error: str | None = None,
    ) -> Job: ...

    def get_job(self, job_id: str) -> Job: ...

    def list_jobs(
        self,
        *,
        doc_id: str | None = None,
        limit: int | None = None,
    ) -> list[Job]: ...


@runtime_checkable
class DocumentStateStore(Protocol):
    def get(self, doc_id: str) -> DocumentIndexState | None: ...

    def get_by_source(self, source: str) -> DocumentIndexState | None: ...

    def save(self, state: DocumentIndexState) -> None: ...

    def delete(self, doc_id: str) -> None: ...


class InMemoryJobTracker:
    """Thread-safe in-memory job tracker."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()

    def create_job(
        self,
        *,
        source: str,
        doc_id: str | None = None,
        sha256: str | None = None,
    ) -> Job:
        now = _now()
        job = Job(
            job_id=str(uuid.uuid4()),
            doc_id=doc_id,
            source=source,
            sha256=sha256,
            state=JobState.QUEUED,
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._jobs[job.job_id] = job
        return job.model_copy(deep=True)

    def update_job(
        self,
        job_id: str,
        *,
        doc_id: str | None = None,
        sha256: str | None = None,
    ) -> Job:
        with self._lock:
            job = self._get_locked(job_id)
            updated = job.model_copy(
                update={
                    "doc_id": doc_id if doc_id is not None else job.doc_id,
                    "sha256": sha256 if sha256 is not None else job.sha256,
                    "updated_at": _now(),
                }
            )
            # Validate through Pydantic (for example sha256 pattern).
            updated = Job.model_validate(updated.model_dump())
            self._jobs[job_id] = updated
            return updated.model_copy(deep=True)

    def transition(
        self,
        job_id: str,
        state: JobState,
        *,
        error: str | None = None,
    ) -> Job:
        with self._lock:
            job = self._get_locked(job_id)
            updated = _apply_transition(job, state, error=error, now=_now())
            self._jobs[job_id] = updated
            return updated.model_copy(deep=True)

    def get_job(self, job_id: str) -> Job:
        with self._lock:
            return self._get_locked(job_id).model_copy(deep=True)

    def list_jobs(
        self,
        *,
        doc_id: str | None = None,
        limit: int | None = None,
    ) -> list[Job]:
        with self._lock:
            jobs = [job for job in self._jobs.values() if doc_id is None or job.doc_id == doc_id]
        jobs.sort(key=lambda job: (job.created_at, job.job_id), reverse=True)
        if limit is not None:
            jobs = jobs[: max(0, limit)]
        return [job.model_copy(deep=True) for job in jobs]

    def _get_locked(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(f"Job not found: {job_id}")
        return job

    def close(self) -> None:
        return None

    def __enter__(self) -> InMemoryJobTracker:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class InMemoryDocumentStateStore:
    """Thread-safe in-memory document hash store."""

    def __init__(self) -> None:
        self._states: dict[str, DocumentIndexState] = {}
        self._by_source: dict[str, str] = {}
        self._lock = threading.RLock()

    def get(self, doc_id: str) -> DocumentIndexState | None:
        with self._lock:
            state = self._states.get(doc_id)
            return state.model_copy(deep=True) if state is not None else None

    def get_by_source(self, source: str) -> DocumentIndexState | None:
        if not source:
            return None
        with self._lock:
            doc_id = self._by_source.get(source)
            if doc_id is None:
                return None
            state = self._states.get(doc_id)
            return state.model_copy(deep=True) if state is not None else None

    def save(self, state: DocumentIndexState) -> None:
        with self._lock:
            previous = self._states.get(state.doc_id)
            if (
                previous is not None
                and previous.source
                and self._by_source.get(previous.source) == state.doc_id
            ):
                self._by_source.pop(previous.source, None)
            if state.source:
                previous_doc_id = self._by_source.get(state.source)
                if previous_doc_id is not None and previous_doc_id != state.doc_id:
                    self._states.pop(previous_doc_id, None)
                self._by_source[state.source] = state.doc_id
            self._states[state.doc_id] = state.model_copy(deep=True)

    def delete(self, doc_id: str) -> None:
        with self._lock:
            state = self._states.pop(doc_id, None)
            if state is not None and state.source and self._by_source.get(state.source) == doc_id:
                self._by_source.pop(state.source, None)

    def close(self) -> None:
        return None

    def __enter__(self) -> InMemoryDocumentStateStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class PostgresJobTracker:
    """PostgreSQL-backed job state tracker."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._ensure_schema()

    def _connect(self) -> Any:
        import psycopg

        return psycopg.connect(self.dsn)

    def _ensure_schema(self) -> None:
        statements = [
            """
            CREATE TABLE IF NOT EXISTS indexing_jobs (
                job_id TEXT PRIMARY KEY,
                doc_id TEXT,
                source TEXT NOT NULL,
                sha256 TEXT,
                state TEXT NOT NULL CHECK (
                    state IN ('queued', 'parsing', 'chunking', 'embedding',
                              'indexing', 'done', 'failed')
                ),
                error TEXT,
                created_at TIMESTAMPTZ NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL,
                started_at TIMESTAMPTZ,
                finished_at TIMESTAMPTZ
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_indexing_jobs_doc_id ON indexing_jobs (doc_id)",
            "CREATE INDEX IF NOT EXISTS idx_indexing_jobs_state ON indexing_jobs (state)",
        ]
        with self._connect() as conn, conn.cursor() as cur:
            for statement in statements:
                cur.execute(statement)

    def create_job(
        self,
        *,
        source: str,
        doc_id: str | None = None,
        sha256: str | None = None,
    ) -> Job:
        now = _now()
        job = Job(
            job_id=str(uuid.uuid4()),
            doc_id=doc_id,
            source=source,
            sha256=sha256,
            state=JobState.QUEUED,
            created_at=now,
            updated_at=now,
        )
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO indexing_jobs "
                "(job_id, doc_id, source, sha256, state, error, "
                "created_at, updated_at, started_at, finished_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    job.job_id,
                    job.doc_id,
                    job.source,
                    job.sha256,
                    job.state.value,
                    job.error,
                    job.created_at,
                    job.updated_at,
                    job.started_at,
                    job.finished_at,
                ),
            )
        return job

    def update_job(
        self,
        job_id: str,
        *,
        doc_id: str | None = None,
        sha256: str | None = None,
    ) -> Job:
        now = _now()
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE indexing_jobs "
                "SET doc_id = COALESCE(%s, doc_id), "
                "    sha256 = COALESCE(%s, sha256), "
                "    updated_at = %s "
                f"WHERE job_id = %s RETURNING {_JOB_COLUMNS}",
                (doc_id, sha256, now, job_id),
            )
            row = cur.fetchone()
        if row is None:
            raise JobNotFoundError(f"Job not found: {job_id}")
        return _row_to_job(row)

    def transition(
        self,
        job_id: str,
        state: JobState,
        *,
        error: str | None = None,
    ) -> Job:
        now = _now()
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {_JOB_COLUMNS} FROM indexing_jobs WHERE job_id = %s FOR UPDATE",
                (job_id,),
            )
            row = cur.fetchone()
            if row is None:
                raise JobNotFoundError(f"Job not found: {job_id}")
            job = _row_to_job(row)
            updated = _apply_transition(job, state, error=error, now=now)
            cur.execute(
                "UPDATE indexing_jobs "
                "SET state = %s, error = %s, updated_at = %s, "
                "    started_at = %s, finished_at = %s "
                f"WHERE job_id = %s RETURNING {_JOB_COLUMNS}",
                (
                    updated.state.value,
                    updated.error,
                    updated.updated_at,
                    updated.started_at,
                    updated.finished_at,
                    job_id,
                ),
            )
            updated_row = cur.fetchone()
        if updated_row is None:  # pragma: no cover - locked row must exist
            raise JobNotFoundError(f"Job not found: {job_id}")
        return _row_to_job(updated_row)

    def get_job(self, job_id: str) -> Job:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {_JOB_COLUMNS} FROM indexing_jobs WHERE job_id = %s",
                (job_id,),
            )
            row = cur.fetchone()
        if row is None:
            raise JobNotFoundError(f"Job not found: {job_id}")
        return _row_to_job(row)

    def list_jobs(
        self,
        *,
        doc_id: str | None = None,
        limit: int | None = None,
    ) -> list[Job]:
        query = f"SELECT {_JOB_COLUMNS} FROM indexing_jobs"
        params: list[Any] = []
        if doc_id is not None:
            query += " WHERE doc_id = %s"
            params.append(doc_id)
        query += " ORDER BY created_at DESC, job_id DESC"
        if limit is not None:
            query += " LIMIT %s"
            params.append(max(0, limit))
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(query, tuple(params))
            rows = cur.fetchall()
        return [_row_to_job(row) for row in rows]

    def close(self) -> None:
        return None

    def __enter__(self) -> PostgresJobTracker:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class PostgresDocumentStateStore:
    """PostgreSQL-backed store of each document's last indexed hash."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._ensure_schema()

    def _connect(self) -> Any:
        import psycopg

        return psycopg.connect(self.dsn)

    def _ensure_schema(self) -> None:
        statements = [
            """
            CREATE TABLE IF NOT EXISTS indexed_documents (
                doc_id TEXT PRIMARY KEY,
                source TEXT NOT NULL DEFAULT '',
                sha256 TEXT NOT NULL,
                point_count INTEGER NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL
            )
            """,
            "ALTER TABLE indexed_documents "
            "ADD COLUMN IF NOT EXISTS source TEXT NOT NULL DEFAULT ''",
            "CREATE INDEX IF NOT EXISTS idx_indexed_documents_source "
            "ON indexed_documents (source)",
        ]
        with self._connect() as conn, conn.cursor() as cur:
            for statement in statements:
                cur.execute(statement)

    def get(self, doc_id: str) -> DocumentIndexState | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT doc_id, source, sha256, point_count, updated_at "
                "FROM indexed_documents WHERE doc_id = %s",
                (doc_id,),
            )
            row = cur.fetchone()
        return _row_to_document_state(row) if row is not None else None

    def get_by_source(self, source: str) -> DocumentIndexState | None:
        if not source:
            return None
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT doc_id, source, sha256, point_count, updated_at "
                "FROM indexed_documents WHERE source = %s "
                "ORDER BY updated_at DESC LIMIT 1",
                (source,),
            )
            row = cur.fetchone()
        return _row_to_document_state(row) if row is not None else None

    def save(self, state: DocumentIndexState) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            if state.source:
                cur.execute(
                    "DELETE FROM indexed_documents WHERE source = %s AND doc_id <> %s",
                    (state.source, state.doc_id),
                )
            cur.execute(
                "INSERT INTO indexed_documents "
                "(doc_id, source, sha256, point_count, updated_at) "
                "VALUES (%s, %s, %s, %s, %s) "
                "ON CONFLICT (doc_id) DO UPDATE SET "
                "source = EXCLUDED.source, "
                "sha256 = EXCLUDED.sha256, "
                "point_count = EXCLUDED.point_count, "
                "updated_at = EXCLUDED.updated_at",
                (
                    state.doc_id,
                    state.source,
                    state.sha256,
                    state.point_count,
                    state.updated_at,
                ),
            )

    def delete(self, doc_id: str) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM indexed_documents WHERE doc_id = %s", (doc_id,))

    def close(self) -> None:
        return None

    def __enter__(self) -> PostgresDocumentStateStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _row_to_document_state(row: Any) -> DocumentIndexState:
    return DocumentIndexState.model_validate(
        {
            "doc_id": row[0],
            "source": row[1],
            "sha256": row[2],
            "point_count": row[3],
            "updated_at": row[4],
        }
    )


def _row_to_job(row: Any) -> Job:
    return Job.model_validate(
        {
            "job_id": row[0],
            "doc_id": row[1],
            "source": row[2],
            "sha256": row[3],
            "state": row[4],
            "error": row[5],
            "created_at": row[6],
            "updated_at": row[7],
            "started_at": row[8],
            "finished_at": row[9],
        }
    )
