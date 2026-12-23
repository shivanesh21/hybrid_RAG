"""Consistent JSON error handling for the API."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from hybrid_rag.api.errors import APIError, current_request_id
from hybrid_rag.api.middleware import new_request_id
from hybrid_rag.generation.errors import (
    GenerationError,
    GenerationTimeoutError,
)
from hybrid_rag.generation.errors import RateLimitError as GenerationRateLimitError
from hybrid_rag.indexing.errors import (
    IndexingError,
    InvalidJobTransitionError,
    JobNotFoundError,
)
from hybrid_rag.ingestion.errors import DocumentTooLargeError, IngestionError
from hybrid_rag.query.errors import QueryProcessingError
from hybrid_rag.retrieval.errors import RetrievalError

logger = logging.getLogger("hybrid_rag.api.errors")

_STATUS_CODES: dict[int, str] = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    502: "bad_gateway",
    503: "service_unavailable",
    504: "gateway_timeout",
}


def _request_id(request: Request) -> str:
    value = getattr(request.state, "request_id", None)
    if value:
        return str(value)
    return current_request_id() or new_request_id()


def error_response(
    request: Request,
    *,
    status_code: int,
    code: str,
    message: str,
    details: Any | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    request_id = _request_id(request)
    payload = {
        "detail": message,
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id,
            "details": details,
        },
    }
    return JSONResponse(
        status_code=status_code,
        content=jsonable_encoder(payload),
        headers=headers,
    )


def _validation_details(exc: RequestValidationError) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for error in exc.errors():
        item: dict[str, Any] = {
            "loc": list(error.get("loc", [])),
            "msg": str(error.get("msg", "")),
            "type": str(error.get("type", "")),
        }
        value = error.get("input")
        if value is None or isinstance(value, (str, int, float, bool)):
            item["input"] = value
        details.append(item)
    return details


def register_exception_handlers(app: FastAPI) -> None:
    """Install handlers producing one error envelope for every failure."""

    @app.exception_handler(APIError)
    async def _handle_api_error(request: Request, exc: APIError) -> JSONResponse:
        return error_response(
            request,
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            details=exc.details,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return error_response(
            request,
            status_code=422,
            code="validation_error",
            message="Request validation failed.",
            details=_validation_details(exc),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        status = int(exc.status_code)
        code = _STATUS_CODES.get(status, "http_error")
        message = exc.detail if isinstance(exc.detail, str) else "Request failed."
        if isinstance(exc.detail, str) and exc.detail.lower() == "not found":
            message = "Resource not found."
        return error_response(
            request,
            status_code=status,
            code=code,
            message=message,
            headers=dict(exc.headers) if exc.headers else None,
        )

    @app.exception_handler(DocumentTooLargeError)
    async def _handle_too_large(
        request: Request,
        exc: DocumentTooLargeError,
    ) -> JSONResponse:
        return error_response(
            request,
            status_code=413,
            code="payload_too_large",
            message=str(exc),
        )

    @app.exception_handler(IngestionError)
    async def _handle_ingestion_error(
        request: Request,
        exc: IngestionError,
    ) -> JSONResponse:
        return error_response(
            request,
            status_code=422,
            code="ingestion_failed",
            message=str(exc),
        )

    @app.exception_handler(JobNotFoundError)
    async def _handle_job_not_found(
        request: Request,
        exc: JobNotFoundError,
    ) -> JSONResponse:
        return error_response(
            request,
            status_code=404,
            code="job_not_found",
            message=str(exc),
        )

    @app.exception_handler(InvalidJobTransitionError)
    async def _handle_invalid_transition(
        request: Request,
        exc: InvalidJobTransitionError,
    ) -> JSONResponse:
        return error_response(
            request,
            status_code=409,
            code="invalid_job_transition",
            message=str(exc),
        )

    @app.exception_handler(IndexingError)
    async def _handle_indexing_error(
        request: Request,
        exc: IndexingError,
    ) -> JSONResponse:
        return error_response(
            request,
            status_code=503,
            code="indexing_failed",
            message=str(exc),
        )

    @app.exception_handler(QueryProcessingError)
    async def _handle_query_error(
        request: Request,
        exc: QueryProcessingError,
    ) -> JSONResponse:
        return error_response(
            request,
            status_code=422,
            code="query_processing_failed",
            message=str(exc),
        )

    @app.exception_handler(RetrievalError)
    async def _handle_retrieval_error(
        request: Request,
        exc: RetrievalError,
    ) -> JSONResponse:
        return error_response(
            request,
            status_code=502,
            code="retrieval_failed",
            message=str(exc),
        )

    @app.exception_handler(GenerationTimeoutError)
    async def _handle_generation_timeout(
        request: Request,
        exc: GenerationTimeoutError,
    ) -> JSONResponse:
        return error_response(
            request,
            status_code=504,
            code="generation_timeout",
            message=str(exc),
        )

    @app.exception_handler(GenerationRateLimitError)
    async def _handle_generation_rate_limit(
        request: Request,
        exc: GenerationRateLimitError,
    ) -> JSONResponse:
        headers: dict[str, str] = {}
        if exc.retry_after is not None:
            headers["Retry-After"] = str(max(1, int(exc.retry_after + 0.999)))
        return error_response(
            request,
            status_code=429,
            code="upstream_rate_limited",
            message=str(exc),
            headers=headers or None,
        )

    @app.exception_handler(GenerationError)
    async def _handle_generation_error(
        request: Request,
        exc: GenerationError,
    ) -> JSONResponse:
        return error_response(
            request,
            status_code=502,
            code="generation_failed",
            message=str(exc),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        request_id = _request_id(request)
        logger.exception(
            "unhandled API error request_id=%s error=%s",
            request_id,
            exc,
        )
        return error_response(
            request,
            status_code=500,
            code="internal_error",
            message="An unexpected internal error occurred.",
        )
