"""Public models for indexing jobs and outcomes."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class JobState(StrEnum):
    """Indexing job lifecycle."""

    QUEUED = "queued"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    DONE = "done"
    FAILED = "failed"


ALLOWED_TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    JobState.QUEUED: frozenset({JobState.PARSING, JobState.FAILED}),
    JobState.PARSING: frozenset({JobState.CHUNKING, JobState.FAILED}),
    JobState.CHUNKING: frozenset({JobState.EMBEDDING, JobState.FAILED}),
    JobState.EMBEDDING: frozenset({JobState.INDEXING, JobState.FAILED}),
    JobState.INDEXING: frozenset({JobState.DONE, JobState.FAILED}),
    JobState.DONE: frozenset(),
    JobState.FAILED: frozenset(),
}

TERMINAL_JOB_STATES = frozenset({JobState.DONE, JobState.FAILED})


class Job(BaseModel):
    """Tracked state of one indexing run."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=1)
    doc_id: str | None = None
    source: str
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    state: JobState
    error: str | None = None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class DocumentIndexState(BaseModel):
    """Last successfully indexed content hash and point count for a document."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    source: str = Field(
        default="",
        description="Original path or URL, used to detect content changes for the same source.",
    )
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    point_count: int = Field(ge=0)
    updated_at: datetime


class IndexOutcome(BaseModel):
    """Summary returned after a job reaches ``done``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["indexed", "reindexed", "skipped"]
    job: Job
    doc_id: str
    sha256: str
    chunk_count: int = Field(ge=0)
    indexed_count: int = Field(ge=0)
    deleted_existing: bool = False

    @model_validator(mode="after")
    def _validate_done(self) -> IndexOutcome:
        if self.job.state is not JobState.DONE:
            raise ValueError("IndexOutcome.job must be in the done state")
        return self
