"""HTTP routes for documents, jobs, queries, search and health probes."""

from __future__ import annotations

import contextlib
import hashlib
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from hybrid_rag.api.container import APIContainer
from hybrid_rag.api.dependencies import ContainerDep, get_container, get_request_id, require_access
from hybrid_rag.api.errors import APIError
from hybrid_rag.api.pipeline import (
    execute_query,
    execute_search,
    prepare_streaming_context,
    to_query_response,
)
from hybrid_rag.api.schemas import (
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentSummary,
    DocumentUploadResponse,
    HealthResponse,
    JobResponse,
    QueryRequest,
    QueryResponse,
    ReadinessResponse,
    SearchRequest,
    SearchResponse,
)
from hybrid_rag.indexing.errors import JobNotFoundError
from hybrid_rag.ingestion.hashing import doc_id_from_hash

_UPLOAD_CHUNK_BYTES = 1024 * 1024


def _safe_filename(raw: str | None) -> str:
    candidate = (raw or "").replace("\\", "/").split("/")[-1].strip()
    candidate = candidate.replace("\x00", "")
    if not candidate or candidate in {".", ".."}:
        return "upload"
    return candidate[:255]


def _clean_tags(values: list[str] | None) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        for part in value.split(","):
            tag = part.strip()
            if tag and tag not in seen:
                seen.add(tag)
                cleaned.append(tag)
    return cleaned


protected_router = APIRouter(dependencies=[Depends(require_access)])
health_router = APIRouter()


@protected_router.post(
    "/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["documents"],
    summary="Upload a document for asynchronous ingestion",
)
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    container: ContainerDep,
    file: Annotated[UploadFile, File(description="Document file to ingest")],
    title: Annotated[str | None, Form(description="Optional document title")] = None,
    tags: Annotated[list[str] | None, Form(description="Optional tags")] = None,
) -> DocumentUploadResponse:
    filename = _safe_filename(file.filename)
    max_bytes = container.upload_limit_bytes
    upload_dir = container.prepare_upload_dir()
    suffix = Path(filename).suffix[:32]
    content_type = file.content_type

    fd, raw_path = tempfile.mkstemp(
        prefix="upload-",
        suffix=suffix,
        dir=upload_dir,
    )
    temp_path = Path(raw_path)
    digest = hashlib.sha256()
    total = 0
    try:
        with os.fdopen(fd, "wb") as temp:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise APIError(
                        status.HTTP_413_CONTENT_TOO_LARGE,
                        "payload_too_large",
                        f"Uploaded file exceeds the {max_bytes} byte limit.",
                        details={"max_upload_size_bytes": max_bytes},
                    )
                digest.update(chunk)
                temp.write(chunk)
        if total == 0:
            raise APIError(
                status.HTTP_400_BAD_REQUEST,
                "empty_file",
                "Uploaded file is empty.",
            )
    except BaseException:
        with contextlib.suppress(Exception):
            await file.close()
        temp_path.unlink(missing_ok=True)
        raise
    else:
        await file.close()

    sha256 = digest.hexdigest()
    doc_id = doc_id_from_hash(sha256)
    clean_title = title.strip() if title and title.strip() else None
    clean_tags = _clean_tags(tags)
    declared_mime = None
    if content_type and content_type.lower() not in {
        "application/octet-stream",
        "binary/octet-stream",
    }:
        declared_mime = content_type

    try:
        job = container.indexing.jobs.create_job(
            source=filename,
            doc_id=doc_id,
            sha256=sha256,
        )
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        raise APIError(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "ingestion_unavailable",
            "Could not create an ingestion job.",
        ) from exc

    container.mark_upload_pending(doc_id)
    background_tasks.add_task(
        container.process_upload,
        job_id=job.job_id,
        temp_path=temp_path,
        filename=filename,
        title=clean_title,
        tags=clean_tags,
        declared_mime_type=declared_mime,
    )
    request.state.upload_doc_id = doc_id
    return DocumentUploadResponse(
        doc_id=doc_id,
        job_id=job.job_id,
        filename=filename,
        sha256=sha256,
        size_bytes=total,
    )


@protected_router.get(
    "/documents",
    response_model=DocumentListResponse,
    tags=["documents"],
    summary="List documents with status, page and chunk counts",
)
def list_documents(
    container: ContainerDep,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> DocumentListResponse:
    items, total = container.list_documents(page=page, page_size=page_size)
    return DocumentListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
    )


@protected_router.get(
    "/documents/{doc_id}",
    response_model=DocumentSummary,
    tags=["documents"],
    summary="Get document metadata and ingestion status",
)
def get_document(doc_id: str, container: ContainerDep) -> DocumentSummary:
    document = container.get_document(doc_id)
    if document is None:
        raise APIError(
            status.HTTP_404_NOT_FOUND,
            "document_not_found",
            f"Document not found: {doc_id}",
        )
    return document


@protected_router.delete(
    "/documents/{doc_id}",
    response_model=DeleteDocumentResponse,
    tags=["documents"],
    summary="Delete a document and all of its vectors",
)
def delete_document(doc_id: str, container: ContainerDep) -> DeleteDocumentResponse:
    removed = container.delete_document(doc_id)
    if removed is None:
        raise APIError(
            status.HTTP_404_NOT_FOUND,
            "document_not_found",
            f"Document not found: {doc_id}",
        )
    return DeleteDocumentResponse(
        doc_id=doc_id,
        deleted=True,
        removed_chunks=removed,
    )


@protected_router.get(
    "/jobs/{job_id}",
    response_model=JobResponse,
    tags=["jobs"],
    summary="Get ingestion progress for a job",
)
def get_job(job_id: str, container: ContainerDep) -> JobResponse:
    try:
        job = container.indexing.jobs.get_job(job_id)
    except JobNotFoundError as exc:
        raise APIError(
            status.HTTP_404_NOT_FOUND,
            "job_not_found",
            f"Job not found: {job_id}",
        ) from exc
    return JobResponse.from_job(job)


@protected_router.post(
    "/query",
    response_model=QueryResponse,
    tags=["query"],
    summary="Answer a question with grounded citations",
)
async def query(
    request: Request,
    payload: QueryRequest,
    container: ContainerDep,
) -> QueryResponse:
    request_id = get_request_id(request)
    result = await run_in_threadpool(
        execute_query,
        container,
        payload,
        request_id=request_id,
    )
    return to_query_response(result)


@protected_router.post(
    "/query/stream",
    tags=["query"],
    summary="Stream a grounded answer as Server-Sent Events",
    responses={
        200: {
            "content": {"text/event-stream": {}},
            "description": "SSE frames named token, done and error.",
        }
    },
)
async def query_stream(
    request: Request,
    payload: QueryRequest,
    container: ContainerDep,
) -> StreamingResponse:
    request_id = get_request_id(request)
    assembled, history = await run_in_threadpool(
        prepare_streaming_context,
        container,
        payload,
        request_id=request_id,
    )

    def event_frames() -> Iterator[str]:
        yield from container.generation.stream_sse(
            payload.query,
            assembled,
            history=history,
            request_id=request_id,
        )

    return StreamingResponse(
        event_frames(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@protected_router.post(
    "/search",
    response_model=SearchResponse,
    tags=["search"],
    summary="Retrieve ranked chunks with per-stage scores (no LLM)",
)
async def search(
    payload: SearchRequest,
    container: ContainerDep,
) -> SearchResponse:
    return await run_in_threadpool(execute_search, container, payload)


@health_router.get(
    "/health",
    response_model=HealthResponse,
    tags=["health"],
    summary="Liveness probe",
)
def health() -> HealthResponse:
    return HealthResponse()


@health_router.get(
    "/ready",
    response_model=ReadinessResponse,
    tags=["health"],
    summary="Readiness probe for Qdrant, database and models",
)
async def ready(
    response: Response,
    container: Annotated[APIContainer, Depends(get_container)],
) -> ReadinessResponse:
    report = await run_in_threadpool(container.readiness)
    if report.status != "ready":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return report
