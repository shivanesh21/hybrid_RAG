"""FastAPI dependency providers."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request, Response

from hybrid_rag.api.auth import Principal, authenticate, enforce_rate_limit
from hybrid_rag.api.container import APIContainer
from hybrid_rag.api.errors import current_request_id
from hybrid_rag.api.middleware import new_request_id


def get_container(request: Request) -> APIContainer:
    container = getattr(request.app.state, "container", None)
    if not isinstance(container, APIContainer):
        raise RuntimeError("API container is not attached to app.state.container")
    return container


ContainerDep = Annotated[APIContainer, Depends(get_container)]


def get_request_id(request: Request) -> str:
    value = getattr(request.state, "request_id", None)
    if value:
        return str(value)
    return current_request_id() or new_request_id()


def require_access(
    request: Request,
    response: Response,
    container: ContainerDep,
) -> Principal:
    """Authenticate (when configured) and enforce the per-key rate limit."""

    principal = authenticate(request, container.settings)
    if container.settings.rate_limit_enabled:
        decision = enforce_rate_limit(container.rate_limiter, principal)
        response.headers["X-RateLimit-Limit"] = str(decision.limit)
        response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
        response.headers["X-RateLimit-Reset"] = str(decision.retry_after_seconds)
    return principal
