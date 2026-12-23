"""Minimal OpenAI-compatible chat client used by Module 4.

Only a lightweight chat-completions call is needed for query rewriting and
optional expansion, so this avoids pulling in a provider SDK.  The client is
easy to replace in tests through the :class:`ChatClient` protocol.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import httpx

from hybrid_rag.query.errors import QueryProcessingError


@runtime_checkable
class ChatClient(Protocol):
    """Minimal chat-completion interface used by rewriters and expanders."""

    def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
    ) -> str: ...


class OpenAICompatibleChatClient:
    """Call ``/chat/completions`` on an OpenAI-compatible endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        timeout_seconds: float = 20.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._client = client or httpx.Client(timeout=timeout_seconds)
        self._owns_client = client is None

    def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Send a chat completion request and return the assistant message."""

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        response = self._client.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
        )
        if response.status_code >= 400:
            raise QueryProcessingError(
                f"LLM request failed with status {response.status_code}: " f"{response.text[:300]}"
            )
        try:
            data: Any = response.json()
            content = data["choices"][0]["message"]["content"]
        except Exception as exc:
            raise QueryProcessingError(
                "LLM response did not contain choices[0].message.content"
            ) from exc
        if not isinstance(content, str) or not content.strip():
            raise QueryProcessingError("LLM returned an empty response")
        return content.strip()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenAICompatibleChatClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
