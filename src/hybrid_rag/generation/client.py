"""OpenAI-compatible streaming chat client used by Module 8.

The client calls ``POST /chat/completions`` with ``stream: true`` and parses the
provider's Server-Sent Events into :class:`StreamDelta` objects.  It is kept
small and replaceable through the :class:`StreamingChatClient` protocol so the
generation service can be tested without network access.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import httpx

from hybrid_rag.generation.errors import (
    GenerationTimeoutError,
    ProviderError,
    RateLimitError,
)
from hybrid_rag.generation.models import ChatMessage, TokenUsage


@dataclass(slots=True)
class StreamDelta:
    """One streamed provider delta: answer text and/or token usage."""

    text: str = ""
    usage: TokenUsage | None = None


@runtime_checkable
class StreamingChatClient(Protocol):
    """Minimal streaming chat-completion interface."""

    def stream_chat(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessage],
        temperature: float,
        max_tokens: int,
    ) -> Iterator[StreamDelta]: ...


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return max(0.0, seconds)


def _usage_from_payload(usage: Any) -> TokenUsage | None:
    if not isinstance(usage, dict):
        return None
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    total = int(usage.get("total_tokens") or 0)
    if total == 0:
        total = prompt + completion
    if prompt == 0 and completion == 0 and total == 0:
        return None
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        estimated=False,
    )


class OpenAICompatibleStreamClient:
    """Stream ``/chat/completions`` SSE responses from an OpenAI-compatible API."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client = client or httpx.Client(timeout=timeout_seconds)
        self._owns_client = client is None

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def stream_chat(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessage],
        temperature: float,
        max_tokens: int,
    ) -> Iterator[StreamDelta]:
        payload = {
            "model": model,
            "messages": [message.model_dump() for message in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        try:
            with self._client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    body = response.read().decode("utf-8", errors="replace")[:300]
                    if response.status_code == 429:
                        raise RateLimitError(
                            f"LLM rate limit (429): {body}",
                            retry_after=_parse_retry_after(response.headers.get("retry-after")),
                        )
                    raise ProviderError(
                        f"LLM request failed with status {response.status_code}: {body}",
                        retryable=response.status_code >= 500 or response.status_code == 408,
                        status_code=response.status_code,
                    )

                for line in response.iter_lines():
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        break
                    try:
                        chunk: Any = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(chunk, dict):
                        continue

                    usage = _usage_from_payload(chunk.get("usage"))
                    text = ""
                    choices = chunk.get("choices")
                    if isinstance(choices, list) and choices:
                        first = choices[0]
                        if isinstance(first, dict):
                            delta = first.get("delta")
                            if isinstance(delta, dict):
                                content = delta.get("content")
                                if isinstance(content, str):
                                    text = content
                    if text or usage is not None:
                        yield StreamDelta(text=text, usage=usage)
        except (RateLimitError, ProviderError):
            raise
        except httpx.TimeoutException as exc:
            raise GenerationTimeoutError(f"LLM request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"LLM network error: {exc}",
                retryable=True,
            ) from exc

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenAICompatibleStreamClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
