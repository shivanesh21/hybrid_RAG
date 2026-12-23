from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from hybrid_rag.query import (
    LLMQueryRewriter,
    NullQueryRewriter,
    OpenAICompatibleChatClient,
    QueryProcessingError,
)
from hybrid_rag.query.models import ChatMessage


class FakeChatClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        self.calls.append(
            {
                "system": system,
                "user": user,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        return self.responses.pop(0)


def test_rewriter_returns_query_without_history() -> None:
    client = FakeChatClient([])
    rewriter = LLMQueryRewriter(client)
    assert rewriter.rewrite("standalone question", []) == "standalone question"
    assert client.calls == []


def test_rewriter_turns_followup_into_standalone_query() -> None:
    client = FakeChatClient(['Standalone query: "What are the limits of Qdrant\'s free tier?"'])
    rewriter = LLMQueryRewriter(client, max_history_messages=4, max_tokens=99, temperature=0.1)
    history = [
        ChatMessage(role="user", content="Tell me about Qdrant."),
        ChatMessage(role="assistant", content="Qdrant is a vector database."),
    ]
    result = rewriter.rewrite("what about its limits?", history)
    assert result == "What are the limits of Qdrant's free tier?"
    call = client.calls[0]
    assert "user: Tell me about Qdrant." in call["user"]
    assert "assistant: Qdrant is a vector database." in call["user"]
    assert "Latest question: what about its limits?" in call["user"]
    assert "standalone" in call["system"].lower()
    assert call["max_tokens"] == 99
    assert call["temperature"] == 0.1


def test_rewriter_limits_history_messages() -> None:
    client = FakeChatClient(["rewritten"])
    rewriter = LLMQueryRewriter(client, max_history_messages=2)
    history = [
        ChatMessage(role="user", content="oldest"),
        ChatMessage(role="assistant", content="older"),
        ChatMessage(role="user", content="recent user"),
        ChatMessage(role="assistant", content="recent assistant"),
    ]
    assert rewriter.rewrite("follow-up", history) == "rewritten"
    prompt = client.calls[0]["user"]
    assert "oldest" not in prompt
    assert "older" not in prompt
    assert "recent user" in prompt
    assert "recent assistant" in prompt


def test_rewriter_empty_response_raises() -> None:
    rewriter = LLMQueryRewriter(FakeChatClient(["   "]))
    with pytest.raises(QueryProcessingError, match="empty"):
        rewriter.rewrite("follow-up", [ChatMessage(role="user", content="hi")])


def test_rewriter_rejects_invalid_history_limit() -> None:
    with pytest.raises(ValueError, match="max_history_messages"):
        LLMQueryRewriter(FakeChatClient([]), max_history_messages=0)


def test_null_rewriter_returns_unchanged() -> None:
    rewriter = NullQueryRewriter()
    assert rewriter.rewrite("what about its limits?", []) == "what about its limits?"


def test_openai_compatible_client_sends_chat_completion_request() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "  rewritten query  "}}]},
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatibleChatClient(
        base_url="http://llm.local/v1/",
        api_key="secret-key",
        model="tiny-model",
        client=http_client,
    )
    content = client.complete(
        system="system prompt",
        user="user prompt",
        max_tokens=42,
        temperature=0.2,
    )
    assert content == "rewritten query"
    request = captured[0]
    assert str(request.url) == "http://llm.local/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer secret-key"
    payload = json.loads(request.content)
    assert payload["model"] == "tiny-model"
    assert payload["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]
    assert payload["max_tokens"] == 42
    assert payload["temperature"] == 0.2
    http_client.close()


def test_openai_compatible_client_omits_empty_api_key() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatibleChatClient(base_url="http://llm.local/v1", client=http_client)
    assert client.complete(system="s", user="u", max_tokens=1, temperature=0.0) == "ok"
    assert "Authorization" not in captured[0].headers
    http_client.close()


def test_openai_compatible_client_http_error_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="overloaded")

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatibleChatClient(base_url="http://llm.local/v1", client=http_client)
    with pytest.raises(QueryProcessingError, match="503"):
        client.complete(system="s", user="u", max_tokens=1, temperature=0.0)
    http_client.close()


def test_openai_compatible_client_malformed_response_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatibleChatClient(base_url="http://llm.local/v1", client=http_client)
    with pytest.raises(QueryProcessingError, match="choices"):
        client.complete(system="s", user="u", max_tokens=1, temperature=0.0)
    http_client.close()


def test_openai_compatible_client_empty_content_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "  "}}]})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatibleChatClient(base_url="http://llm.local/v1", client=http_client)
    with pytest.raises(QueryProcessingError, match="empty"):
        client.complete(system="s", user="u", max_tokens=1, temperature=0.0)
    http_client.close()
