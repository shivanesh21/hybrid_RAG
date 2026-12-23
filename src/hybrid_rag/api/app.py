"""FastAPI application factory for the hybrid RAG HTTP API."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from hybrid_rag.api.config import APISettings
from hybrid_rag.api.container import APIContainer
from hybrid_rag.api.handlers import register_exception_handlers
from hybrid_rag.api.middleware import RequestIDMiddleware
from hybrid_rag.api.routes import health_router, protected_router

API_VERSION = "0.1.0"


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        yield
    finally:
        container = getattr(app.state, "container", None)
        if isinstance(container, APIContainer):
            container.close()


def create_app(
    settings: APISettings | None = None,
    *,
    config_path: str | Path | None = None,
    container: APIContainer | None = None,
    **container_kwargs: Any,
) -> FastAPI:
    """Create a configured FastAPI app.

    ``container`` may be supplied directly, or any :class:`APIContainer`
    keyword service/settings overrides can be passed for dependency injection.
    """

    api_container = container or APIContainer(
        settings,
        config_path=config_path,
        **container_kwargs,
    )
    api_settings = api_container.settings
    docs_enabled = api_settings.docs_enabled

    app = FastAPI(
        title="Hybrid RAG API",
        version=API_VERSION,
        description=(
            "Document ingestion, hybrid retrieval, grounded generation and "
            "readiness probes for the hybrid RAG pipeline."
        ),
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
        lifespan=_lifespan,
    )
    app.state.container = api_container

    allow_credentials = api_settings.cors_allow_credentials and (
        "*" not in api_settings.cors_origins
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(api_settings.cors_origins),
        allow_credentials=allow_credentials,
        allow_methods=list(api_settings.cors_allow_methods),
        allow_headers=list(api_settings.cors_allow_headers),
        expose_headers=[
            "X-Request-ID",
            "Retry-After",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "X-RateLimit-Reset",
        ],
    )
    # Added last so it wraps CORS and every error response.
    app.add_middleware(RequestIDMiddleware)

    register_exception_handlers(app)
    app.include_router(protected_router)
    app.include_router(health_router)
    return app


app = create_app()
