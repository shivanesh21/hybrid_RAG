from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from hybrid_rag.generation import (
    ChatMessage,
    GenerationTimeoutError,
    OpenAICompatibleStreamClient,
    ProviderError,
    RateLimitError,
    StreamDelta,
)


def make_client(handler: Any, **kwargs: Any) -> OpenAICompatibleStreamClient:
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatibleStreamClient(
        base_url="http://llm.local/v1/",
        api_key="secret",
        timeout_seconds=5.0,
        client=http_client,
        **kwargs,
    )


def test_stream_chat_parses_sse_deltas_usage_and_request_payload() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        body = (
            'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
            ": keep-alive comment\n\n"
            'data: {"choices":[{"delta":{}}],"usage":'
            '{"prompt_tokens":11,"completion_tokens":2,"total_tokens":13}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200,
            content=body.encode("utf-8"),
            headers={"content-type": "text/event-stream"},
        )

    client = make_client(handler)
    deltas = list(
        client.stream_chat(
            model="model-a",
            messages=[
                ChatMessage(role="system", content="sys"),
                ChatMessage(role="user", content="hi"),
            ],
            temperature=0.1,
            max_tokens=50,
        )
    )

    assert captured["url"] == "http://llm.local/v1/chat/completions"
    assert captured["headers"]["authorization"] == "Bearer secret"
    assert captured["body"]["model"] == "model-a"
    assert captured["body"]["stream"] is True
    assert captured["body"]["stream_options"] == {"include_usage": True}
    assert captured["body"]["temperature"] == 0.1
    assert captured["body"]["max_tokens"] == 50
    assert [m["role"] for m in captured["body"]["messages"]] == ["system", "user"]
    assert [delta.text for delta in deltas] == ["Hello", " world", ""]
    usage = deltas[-1].usage
    assert usage is not None
    assert usage.prompt_tokens == 11
    assert usage.completion_tokens == 2
    assert usage.total_tokens == 13
    assert usage.estimated is False


def test_stream_chat_ignores_invalid_json_and_non_data_lines() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = (
            "event: message\n"
            "data: not-json\n\n"
            'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":null}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=body.encode("utf-8"))

    client = make_client(handler)
    deltas = list(
        client.stream_chat(
            model="m",
            messages=[ChatMessage(role="user", content="q")],
            temperature=0.0,
            max_tokens=10,
        )
    )
    assert deltas == [StreamDelta(text="ok")]


def test_stream_chat_maps_429_with_retry_after() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"retry-after": "2.5"},
            content=b"slow down",
        )

    client = make_client(handler)
    with pytest.raises(RateLimitError) as exc_info:
        list(
            client.stream_chat(
                model="m",
                messages=[ChatMessage(role="user", content="q")],
                temperature=0.0,
                max_tokens=10,
            )
        )
    error = exc_info.value
    assert error.retryable is True
    assert error.status_code == 429
    assert error.retry_after == 2.5
    assert "slow down" in str(error)


def test_stream_chat_maps_server_and_client_errors() -> None:
    def server_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, content=b"unavailable")

    server_client = make_client(server_handler)
    with pytest.raises(ProviderError) as server_info:
        list(
            server_client.stream_chat(
                model="m",
                messages=[ChatMessage(role="user", content="q")],
                temperature=0.0,
                max_tokens=10,
            )
        )
    assert server_info.value.retryable is True
    assert server_info.value.status_code == 503

    def client_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, content=b"bad request")

    client = make_client(client_handler)
    with pytest.raises(ProviderError) as client_info:
        list(
            client.stream_chat(
                model="m",
                messages=[ChatMessage(role="user", content="q")],
                temperature=0.0,
                max_tokens=10,
            )
        )
    assert client_info.value.retryable is False
    assert client_info.value.status_code == 400


def test_stream_chat_maps_timeouts_and_network_errors() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    client = make_client(timeout_handler)
    with pytest.raises(GenerationTimeoutError, match="timed out"):
        list(
            client.stream_chat(
                model="m",
                messages=[ChatMessage(role="user", content="q")],
                temperature=0.0,
                max_tokens=10,
            )
        )

    def network_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    network_client = make_client(network_handler)
    with pytest.raises(ProviderError) as network_info:
        list(
            network_client.stream_chat(
                model="m",
                messages=[ChatMessage(role="user", content="q")],
                temperature=0.0,
                max_tokens=10,
            )
        )
    assert network_info.value.retryable is True
    assert "network error" in str(network_info.value)
