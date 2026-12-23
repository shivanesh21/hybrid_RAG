"""Conversation-aware query rewriting with a lightweight LLM."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from hybrid_rag.query.errors import QueryProcessingError
from hybrid_rag.query.llm import ChatClient
from hybrid_rag.query.models import ChatMessage

_REWRITE_SYSTEM = (
    "You rewrite the user's latest question into a single standalone search query. "
    "Use the conversation only to resolve references and missing context. "
    "Preserve names, identifiers, dates, quotation marks and filter tokens exactly. "
    "Return only the standalone query, with no explanation or surrounding quotes."
)

_LABEL_RE = re.compile(
    r"^(?:standalone\s+query|rewritten\s+query|query)\s*:\s*",
    re.IGNORECASE,
)


@runtime_checkable
class QueryRewriter(Protocol):
    """Interface for conversation-aware query rewriting."""

    def rewrite(self, query: str, history: Sequence[ChatMessage]) -> str: ...


class NullQueryRewriter:
    """Return the query unchanged when rewriting is disabled/unconfigured."""

    def rewrite(self, query: str, history: Sequence[ChatMessage]) -> str:
        return query


def _clean_rewrite(raw: str) -> str:
    for line in raw.splitlines():
        candidate = line.strip()
        if not candidate:
            continue
        candidate = _LABEL_RE.sub("", candidate)
        candidate = candidate.strip().strip("\"'`“”")
        candidate = re.sub(r"\s+", " ", candidate).strip()
        if candidate:
            return candidate
    return ""


class LLMQueryRewriter:
    """Rewrite follow-up questions using recent conversation history."""

    def __init__(
        self,
        client: ChatClient,
        *,
        max_history_messages: int = 6,
        max_tokens: int = 128,
        temperature: float = 0.0,
    ) -> None:
        if max_history_messages < 1:
            raise ValueError("max_history_messages must be at least 1")
        self.client = client
        self.max_history_messages = max_history_messages
        self.max_tokens = max_tokens
        self.temperature = temperature

    def rewrite(self, query: str, history: Sequence[ChatMessage]) -> str:
        """Turn a follow-up into a standalone query using recent turns."""

        if not history:
            return query

        recent = history[-self.max_history_messages :]
        transcript = "\n".join(f"{message.role}: {message.content}" for message in recent)
        prompt = (
            "Conversation history:\n"
            f"{transcript}\n\n"
            f"Latest question: {query}\n"
            "Standalone query:"
        )
        raw = self.client.complete(
            system=_REWRITE_SYSTEM,
            user=prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        rewritten = _clean_rewrite(raw)
        if not rewritten:
            raise QueryProcessingError("LLM returned an empty rewritten query")
        return rewritten
