from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from hybrid_rag.indexing import (
    DocumentIndexState,
    InMemoryDocumentStateStore,
    InMemoryJobTracker,
    InvalidJobTransitionError,
    JobNotFoundError,
    JobState,
    PostgresDocumentStateStore,
    PostgresJobTracker,
)
from hybrid_rag.indexing.jobs import _row_to_document_state

SHA_A = "a" * 64
SHA_B = "b" * 64


def test_job_runs_through_full_lifecycle() -> None:
    tracker = InMemoryJobTracker()
    job = tracker.create_job(source="manual.pdf")

    for state in (
        JobState.PARSING,
        JobState.CHUNKING,
        JobState.EMBEDDING,
        JobState.INDEXING,
        JobState.DONE,
    ):
        job = tracker.transition(job.job_id, state)

    assert job.state is JobState.DONE
    assert job.started_at is not None
    assert job.finished_at is not None
    assert tracker.get_job(job.job_id).state is JobState.DONE


def test_invalid_transition_is_rejected() -> None:
    tracker = InMemoryJobTracker()
    job = tracker.create_job(source="manual.pdf")

    with pytest.raises(InvalidJobTransitionError, match="queued to chunking"):
        tracker.transition(job.job_id, JobState.CHUNKING)


def test_failed_job_records_error_and_is_terminal() -> None:
    tracker = InMemoryJobTracker()
    job = tracker.create_job(source="manual.pdf")
    job = tracker.transition(job.job_id, JobState.FAILED, error="boom")

    assert job.state is JobState.FAILED
    assert job.error == "boom"
    assert job.finished_at is not None
    with pytest.raises(InvalidJobTransitionError):
        tracker.transition(job.job_id, JobState.PARSING)


def test_update_job_adds_document_identity_and_validates_hash() -> None:
    tracker = InMemoryJobTracker()
    job = tracker.create_job(source="manual.pdf")

    updated = tracker.update_job(job.job_id, doc_id="doc_1", sha256=SHA_A)
    assert updated.doc_id == "doc_1"
    assert updated.sha256 == SHA_A

    with pytest.raises(ValueError):
        tracker.update_job(job.job_id, sha256="not-a-hash")


def test_unknown_job_raises() -> None:
    tracker = InMemoryJobTracker()
    with pytest.raises(JobNotFoundError):
        tracker.get_job("missing")
    with pytest.raises(JobNotFoundError):
        tracker.transition("missing", JobState.PARSING)


def test_in_memory_state_store_tracks_source_and_replaces_old_doc() -> None:
    store = InMemoryDocumentStateStore()
    first = DocumentIndexState(
        doc_id="doc_1",
        source="manual.pdf",
        sha256=SHA_A,
        point_count=3,
        updated_at=datetime.now(UTC),
    )
    store.save(first)

    assert store.get("doc_1") == first
    assert store.get_by_source("manual.pdf") == first
    assert store.get_by_source("") is None

    second = DocumentIndexState(
        doc_id="doc_2",
        source="manual.pdf",
        sha256=SHA_B,
        point_count=4,
        updated_at=datetime.now(UTC),
    )
    store.save(second)

    assert store.get("doc_1") is None
    assert store.get("doc_2") == second
    assert store.get_by_source("manual.pdf") == second

    store.delete("doc_2")
    assert store.get("doc_2") is None
    assert store.get_by_source("manual.pdf") is None


class FakeCursor:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection
        self._row: tuple[Any, ...] | None = None

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self.connection.statements.append((sql, params))
        if "indexed_documents" in sql and "SELECT" in sql:
            now = datetime.now(UTC)
            self._row = ("doc_1", "manual.pdf", SHA_A, 2, now)
        elif "indexing_jobs" in sql and "SELECT" in sql:
            now = datetime.now(UTC)
            self._row = ("job_1", None, "manual.pdf", None, "queued", None, now, now, None, None)

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._row


class FakeConnection:
    def __init__(self) -> None:
        self.statements: list[tuple[str, Any]] = []

    def __enter__(self) -> FakeConnection:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)


class FakePsycopg:
    def __init__(self) -> None:
        self.connections: list[FakeConnection] = []

    def connect(self, dsn: str) -> FakeConnection:
        connection = FakeConnection()
        self.connections.append(connection)
        return connection


def test_postgres_job_tracker_creates_schema_and_records_jobs(monkeypatch: Any) -> None:
    fake = FakePsycopg()
    monkeypatch.setattr("psycopg.connect", fake.connect)

    tracker = PostgresJobTracker("postgresql://test")
    schema_sql = [sql for sql, _ in fake.connections[0].statements]
    assert any("CREATE TABLE IF NOT EXISTS indexing_jobs" in sql for sql in schema_sql)
    assert any("idx_indexing_jobs_doc_id" in sql for sql in schema_sql)

    job = tracker.create_job(source="manual.pdf", doc_id="doc_1", sha256=SHA_A)
    assert job.state is JobState.QUEUED
    insert_sql, params = fake.connections[-1].statements[-1]
    assert "INSERT INTO indexing_jobs" in insert_sql
    assert params[0] == job.job_id
    assert params[1] == "doc_1"
    assert params[4] == "queued"


def test_postgres_document_store_creates_source_column_and_reads_source(
    monkeypatch: Any,
) -> None:
    fake = FakePsycopg()
    monkeypatch.setattr("psycopg.connect", fake.connect)

    store = PostgresDocumentStateStore("postgresql://test")
    schema_sql = [sql for sql, _ in fake.connections[0].statements]
    assert any("source TEXT NOT NULL" in sql for sql in schema_sql)
    assert any("idx_indexed_documents_source" in sql for sql in schema_sql)

    state = store.get_by_source("manual.pdf")
    assert state is not None
    assert state.doc_id == "doc_1"
    assert state.source == "manual.pdf"
    assert state.sha256 == SHA_A

    select_sql, params = fake.connections[-1].statements[-1]
    assert "WHERE source = %s" in select_sql
    assert params == ("manual.pdf",)


def test_row_to_document_state_helper() -> None:
    now = datetime.now(UTC)
    state = _row_to_document_state(("doc_1", "manual.pdf", SHA_A, 5, now))
    assert state.doc_id == "doc_1"
    assert state.source == "manual.pdf"
    assert state.point_count == 5
