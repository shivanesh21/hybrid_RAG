"""Pydantic request and response contracts for the Module 9 HTTP API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from hybrid_rag.generation.models import SourceCard, TokenUsage
from hybrid_rag.indexing.models import Job, JobState
from hybrid_rag.query.models import QueryFilters


class ChatTurn(BaseModel):
    """One prior conversation turn accepted by the API."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def _strip_content(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message content must not be blank")
        return stripped


class QueryRequest(BaseModel):
    """Request body for grounded answers, streaming answers and search."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=32000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=100)
    filters: QueryFilters | None = None
    top_k: int | None = Field(default=None, ge=1, le=100)
    token_budget: int | None = Field(default=None, ge=1, le=100000)

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be blank")
        return stripped


class SearchRequest(BaseModel):
    """Retrieval-only search request (no generation LLM)."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=32000)
    filters: QueryFilters | None = None
    top_k: int | None = Field(default=None, ge=1, le=100)

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be blank")
        return stripped


class DocumentUploadResponse(BaseModel):
    """Accepted asynchronous upload: stable document id plus tracking job id."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    job_id: str
    filename: str
    sha256: str
    size_bytes: int = Field(ge=0)
    status: Literal["queued"] = "queued"


class DocumentSummary(BaseModel):
    """Document metadata with ingestion status, page count and chunk count."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    source: str
    filename: str
    mime_type: str | None = None
    size_bytes: int = Field(default=0, ge=0)
    page_count: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    status: str
    job_id: str | None = None
    sha256: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    error: str | None = None


class DocumentListResponse(BaseModel):
    """Paged document listing."""

    model_config = ConfigDict(extra="forbid")

    items: list[DocumentSummary] = Field(default_factory=list)
    total: int = Field(ge=0)
    page: int = Field(ge=1)
    page_size: int = Field(ge=1)


class DeleteDocumentResponse(BaseModel):
    """Outcome of removing a document and all of its indexed points."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    deleted: bool = True
    removed_chunks: int = Field(ge=0)


class JobResponse(BaseModel):
    """Ingestion progress and lifecycle details for one job."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    doc_id: str | None = None
    source: str
    sha256: str | None = None
    state: JobState
    status: JobState
    error: str | None = None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @classmethod
    def from_job(cls, job: Job) -> JobResponse:
        return cls(
            job_id=job.job_id,
            doc_id=job.doc_id,
            source=job.source,
            sha256=job.sha256,
            state=job.state,
            status=job.state,
            error=job.error,
            created_at=job.created_at,
            updated_at=job.updated_at,
            started_at=job.started_at,
            finished_at=job.finished_at,
        )


class SearchHit(BaseModel):
    """One ranked chunk with per-stage retrieval and rerank scores."""

    model_config = ConfigDict(extra="forbid")

    point_id: str
    chunk_id: str
    text: str = ""
    doc_id: str = ""
    doc_title: str = ""
    source: str | None = None
    page: int | None = None
    page_start: int | None = None
    heading_path: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    chunk_index: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None
    rerank_rank: int | None = None
    rank: int = Field(ge=1)
    labels: list[str] = Field(default_factory=list)
    scores: dict[str, float | int | None] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Retrieval-only search results and pipeline diagnostics."""

    model_config = ConfigDict(extra="forbid")

    query: str
    results: list[SearchHit] = Field(default_factory=list)
    total: int = Field(ge=0)
    dense_count: int = Field(default=0, ge=0)
    sparse_count: int = Field(default=0, ge=0)
    fusion_method: str = "rrf"
    rrf_k: int = 60
    server_side_fusion: bool = False
    deduplicated: int = Field(default=0, ge=0)
    mmr_applied: bool = False
    reranker: str = ""
    model_name: str | None = None
    best_score: float | None = None
    low_confidence: bool = False
    warnings: list[str] = Field(default_factory=list)


class QueryResponse(BaseModel):
    """Non-streaming grounded answer with validated and closest sources."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    question: str
    answer: str
    sources: list[SourceCard] = Field(default_factory=list)
    citations: list[SourceCard] = Field(default_factory=list)
    closest_sources: list[SourceCard] = Field(default_factory=list)
    invalid_citation_tags: list[str] = Field(default_factory=list)
    abstained: bool = False
    low_confidence: bool = False
    model: str | None = None
    fallback_used: bool = False
    attempts: int = Field(default=0, ge=0)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(default=0.0, ge=0.0)
    warnings: list[str] = Field(default_factory=list)


class CheckResult(BaseModel):
    """One readiness dependency check."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "error"]
    detail: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)


class ModelChecks(BaseModel):
    """Readiness of each model component used by the pipeline."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "error"]
    dense: CheckResult
    sparse: CheckResult
    reranker: CheckResult


class ReadinessChecks(BaseModel):
    """All readiness dependency groups."""

    model_config = ConfigDict(extra="forbid")

    qdrant: CheckResult
    database: CheckResult
    models: ModelChecks


class ReadinessResponse(BaseModel):
    """Readiness probe response; HTTP status is 503 when not ready."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready", "not_ready"]
    checks: ReadinessChecks


class HealthResponse(BaseModel):
    """Liveness probe response."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    service: str = "hybrid-rag-api"
    version: str = "0.1.0"


class ErrorInfo(BaseModel):
    """Machine-readable error payload."""

    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    request_id: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    """Consistent error envelope used by every API error handler."""

    model_config = ConfigDict(extra="forbid")

    detail: str
    error: ErrorInfo
