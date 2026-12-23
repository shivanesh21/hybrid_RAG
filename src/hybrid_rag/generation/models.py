"""Public models for grounded generation, streaming events and SSE output."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """One chat message sent to the LLM."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class TokenUsage(BaseModel):
    """Token counts reported by the provider or estimated locally."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated: bool = False


class SourceCard(BaseModel):
    """Citation/source metadata attached to a generated answer."""

    model_config = ConfigDict(extra="forbid")

    tag: str
    chunk_id: str
    doc_id: str
    page: int | None = None
    source_filename: str = ""
    heading: str = ""
    snippet: str = ""


class GenerationResult(BaseModel):
    """Final non-streaming view of one generation request."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    question: str
    answer: str
    raw_answer: str = ""
    citations: list[SourceCard] = Field(default_factory=list)
    closest_sources: list[SourceCard] = Field(default_factory=list)
    invalid_citation_tags: list[str] = Field(default_factory=list)
    abstained: bool = False
    low_confidence: bool = False
    model: str | None = None
    fallback_used: bool = False
    attempts: int = Field(default=0, ge=0)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(default=0.0, ge=0.0)
    warnings: list[str] = Field(default_factory=list)


class TokenEvent(BaseModel):
    """One streamed answer delta."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["token"] = "token"
    text: str


class DoneEvent(BaseModel):
    """Terminal stream event carrying the post-processed result."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["done"] = "done"
    result: GenerationResult


GenerationEvent = TokenEvent | DoneEvent
