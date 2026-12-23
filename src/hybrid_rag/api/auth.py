"""Optional API-key authentication and per-key rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from fastapi import Request

from hybrid_rag.api.config import APISettings
from hybrid_rag.api.errors import APIError


@dataclass(frozen=True, slots=True)
class Principal:
    """Authenticated (or anonymous) caller identity."""

    authenticated: bool
    limiter_key: str
    key_fingerprint: str | None = None


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    """Result of one rate-limit bucket check."""

    allowed: bool
    limit: int
    remaining: int
    reset_after_seconds: float

    @property
    def retry_after_seconds(self) -> int:
        return max(1, int(self.reset_after_seconds + 0.999))


@dataclass(slots=True)
class _Bucket:
    reset_at: float
    count: int


class RateLimiter:
    """Thread-safe fixed-window limiter keyed by API key fingerprint or client."""

    def __init__(
        self,
        requests: int,
        window_seconds: float,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if requests < 1:
            raise ValueError("requests must be at least 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.requests = requests
        self.window_seconds = window_seconds
        self._clock = clock or time.monotonic
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> RateLimitDecision:
        now = self._clock()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None or now >= bucket.reset_at:
                bucket = _Bucket(reset_at=now + self.window_seconds, count=0)
                self._buckets[key] = bucket
            if bucket.count >= self.requests:
                return RateLimitDecision(
                    allowed=False,
                    limit=self.requests,
                    remaining=0,
                    reset_after_seconds=max(0.0, bucket.reset_at - now),
                )
            bucket.count += 1
            return RateLimitDecision(
                allowed=True,
                limit=self.requests,
                remaining=self.requests - bucket.count,
                reset_after_seconds=max(0.0, bucket.reset_at - now),
            )

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


def _extract_key(request: Request) -> str | None:
    header_key = request.headers.get("x-api-key")
    if header_key and header_key.strip():
        return header_key.strip()
    authorization = request.headers.get("authorization")
    if authorization:
        scheme, _, value = authorization.partition(" ")
        if scheme.lower() == "bearer" and value.strip():
            return value.strip()
    return None


def _fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def authenticate(request: Request, settings: APISettings) -> Principal:
    """Validate an optional API key and return the caller principal."""

    keys: Sequence[str] = settings.active_api_keys
    client_host = request.client.host if request.client is not None else "unknown"
    if not keys:
        return Principal(
            authenticated=False,
            limiter_key=f"anonymous:{client_host}",
        )

    provided = _extract_key(request)
    if not provided:
        raise APIError(
            401,
            "unauthorized",
            "API key required. Supply X-API-Key or Authorization: Bearer <key>.",
            headers={"WWW-Authenticate": 'ApiKey realm="hybrid-rag", Bearer'},
        )

    provided_bytes = provided.encode("utf-8")
    matched: str | None = None
    for candidate in keys:
        if hmac.compare_digest(provided_bytes, candidate.encode("utf-8")):
            matched = candidate
    if matched is None:
        raise APIError(
            401,
            "invalid_api_key",
            "The supplied API key is invalid.",
            headers={"WWW-Authenticate": 'ApiKey realm="hybrid-rag", Bearer'},
        )
    fingerprint = _fingerprint(matched)
    return Principal(
        authenticated=True,
        limiter_key=f"key:{fingerprint}",
        key_fingerprint=fingerprint,
    )


def enforce_rate_limit(limiter: RateLimiter, principal: Principal) -> RateLimitDecision:
    """Check the caller's bucket, raising a 429 APIError when exhausted."""

    decision = limiter.check(principal.limiter_key)
    if not decision.allowed:
        raise APIError(
            429,
            "rate_limit_exceeded",
            "Rate limit exceeded for this API key.",
            details={
                "limit": decision.limit,
                "window_seconds": limiter.window_seconds,
                "retry_after_seconds": decision.retry_after_seconds,
            },
            headers={
                "Retry-After": str(decision.retry_after_seconds),
                "X-RateLimit-Limit": str(decision.limit),
                "X-RateLimit-Remaining": "0",
            },
        )
    return decision
