"""API error types and request-id helpers."""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Any

_request_id_var: ContextVar[str | None] = ContextVar("hybrid_rag_request_id", default=None)


class APIError(Exception):
    """An expected HTTP error with a stable machine-readable code."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        details: Any | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details
        self.headers = headers or {}


def set_request_id(value: str | None) -> Token[str | None]:
    return _request_id_var.set(value)


def reset_request_id(token: Token[str | None]) -> None:
    _request_id_var.reset(token)


def current_request_id() -> str | None:
    return _request_id_var.get()
