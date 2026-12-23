"""Exceptions raised by Module 8 generation."""

from __future__ import annotations


class GenerationError(Exception):
    """Base error for grounded generation failures."""


class GenerationTimeoutError(GenerationError):
    """The provider timed out while opening or streaming a request."""


class ProviderError(GenerationError):
    """An LLM provider returned an error response or malformed stream."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = True,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
        self.retry_after = retry_after


class RateLimitError(ProviderError):
    """HTTP 429 from the provider; retry after ``retry_after`` when provided."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(
            message,
            retryable=True,
            status_code=429,
            retry_after=retry_after,
        )
