from __future__ import annotations

from typing import Any

import pytest

from hybrid_rag.query import (
    QueryProcessingError,
    generate_hyde_passage,
    generate_paraphrases,
)


class FakeChatClient:
    def __init__(self, response: str) -> None:
        self.response = response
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
        return self.response


def test_generate_paraphrases_parses_cleans_and_dedupes() -> None:
    client = FakeChatClient(
        "\n".join(
            [
                "1. What are the limits of Qdrant's free tier?",
                '- "Qdrant free tier limitations"',
                "* How much does Qdrant's free tier allow?",
                "what are the limits of qdrant's free tier?",
                "4. Extra fourth query",
            ]
        )
    )
    variants = generate_paraphrases(
        "What are the limits of Qdrant's free tier?",
        client,
        count=3,
        max_tokens=200,
        temperature=0.4,
    )
    assert variants == [
        "Qdrant free tier limitations",
        "How much does Qdrant's free tier allow?",
        "Extra fourth query",
    ]
    call = client.calls[0]
    assert "3 alternative search queries" in call["user"]
    assert call["max_tokens"] == 200
    assert call["temperature"] == 0.4


def test_generate_paraphrases_rejects_invalid_count() -> None:
    with pytest.raises(ValueError, match="count"):
        generate_paraphrases("query", FakeChatClient(""), count=0)


def test_generate_hyde_passage_cleans_response() -> None:
    client = FakeChatClient(
        'Hypothetical answer: "Qdrant\'s free tier\n   allows one node with limited storage."'
    )
    passage = generate_hyde_passage("What is included in Qdrant's free tier?", client)
    assert passage == "Qdrant's free tier allows one node with limited storage."
    assert "hypothetical" in client.calls[0]["system"].lower()


def test_generate_hyde_passage_empty_raises() -> None:
    with pytest.raises(QueryProcessingError, match="empty"):
        generate_hyde_passage("question", FakeChatClient('  "  "  '))
