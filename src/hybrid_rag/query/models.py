"""Public models produced by Module 4 query processing."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class QueryType(StrEnum):
    """Heuristic classification of an effective query."""

    NATURAL = "natural"
    KEYWORD = "keyword"
    CODE = "code"
    MIXED = "mixed"


class ChatMessage(BaseModel):
    """One prior conversation turn supplied to the query rewriter."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def _strip_content(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message content must not be blank")
        return stripped


class QueryFilters(BaseModel):
    """Payload filters attached to a query.

    Lists are OR-ed within each field and fields are combined with AND when
    converted to a Qdrant filter.  All datetimes are normalized to UTC.
    """

    model_config = ConfigDict(extra="forbid")

    doc_ids: list[str] = Field(default_factory=list)
    doc_titles: list[str] = Field(default_factory=list)
    source_types: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    date_from: datetime | None = None
    date_to: datetime | None = None

    @field_validator("doc_ids", "doc_titles", "source_types", "tags")
    @classmethod
    def _clean_values(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for value in values:
            text = value.strip()
            key = text.casefold()
            if text and key not in seen:
                seen.add(key)
                cleaned.append(text)
        return cleaned

    @field_validator("date_from", "date_to")
    @classmethod
    def _as_utc(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _validate_date_range(self) -> QueryFilters:
        if (
            self.date_from is not None
            and self.date_to is not None
            and self.date_from > self.date_to
        ):
            raise ValueError("date_from must be before or equal to date_to")
        return self

    def is_empty(self) -> bool:
        """Return ``True`` when no filter condition is set."""

        return not (
            self.doc_ids
            or self.doc_titles
            or self.source_types
            or self.tags
            or self.date_from is not None
            or self.date_to is not None
        )

    def to_qdrant_filter(self) -> Any:
        """Build a Qdrant ``Filter`` for the Module 3 payload schema.

        Returns ``None`` when the filter is empty.
        """

        from qdrant_client import models

        conditions: list[Any] = []
        if self.doc_ids:
            conditions.append(
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchAny(any=list(self.doc_ids)),
                )
            )
        if self.doc_titles:
            conditions.append(
                models.FieldCondition(
                    key="doc_title",
                    match=models.MatchAny(any=list(self.doc_titles)),
                )
            )
        if self.source_types:
            conditions.append(
                models.FieldCondition(
                    key="source_type",
                    match=models.MatchAny(any=list(self.source_types)),
                )
            )
        if self.tags:
            conditions.append(
                models.FieldCondition(
                    key="tags",
                    match=models.MatchAny(any=list(self.tags)),
                )
            )
        if self.date_from is not None or self.date_to is not None:
            conditions.append(
                models.FieldCondition(
                    key="created_at",
                    range=models.DatetimeRange(
                        gte=self.date_from,
                        lte=self.date_to,
                    ),
                )
            )
        if not conditions:
            return None
        return models.Filter(must=conditions)


class VariantKind(StrEnum):
    """How an extra retrieval query was produced."""

    PARAPHRASE = "paraphrase"
    HYDE = "hyde"


class QueryVariant(BaseModel):
    """An optional extra query for multi-query or HyDE retrieval."""

    model_config = ConfigDict(extra="forbid")

    kind: VariantKind
    query: str = Field(min_length=1)
    dense_query_text: str = Field(min_length=1)
    sparse_query_text: str | None = None
    weight: float = Field(default=1.0, gt=0.0)

    @field_validator("sparse_query_text")
    @classmethod
    def _non_empty_sparse(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("sparse_query_text must not be blank")
        return value


class QueryAnalysis(BaseModel):
    """Heuristic query-type assessment used to weight dense vs sparse retrieval."""

    model_config = ConfigDict(extra="forbid")

    query_type: QueryType
    dense_weight: float = Field(ge=0.0, le=1.0)
    sparse_weight: float = Field(ge=0.0, le=1.0)
    word_count: int = Field(ge=0)
    quoted_phrases: int = Field(ge=0)
    code_tokens: int = Field(ge=0)
    is_long: bool = False

    @model_validator(mode="after")
    def _validate_weights(self) -> QueryAnalysis:
        if abs((self.dense_weight + self.sparse_weight) - 1.0) > 1e-6:
            raise ValueError("dense_weight and sparse_weight must sum to 1.0")
        return self


class ProcessedQuery(BaseModel):
    """Effective retrieval inputs produced from a user question."""

    model_config = ConfigDict(extra="forbid")

    original_query: str
    standalone_query: str = Field(min_length=1)
    dense_query_text: str = Field(min_length=1)
    sparse_query_text: str = Field(min_length=1)
    language: str = Field(min_length=2)
    query_type: QueryType
    dense_weight: float = Field(ge=0.0, le=1.0)
    sparse_weight: float = Field(ge=0.0, le=1.0)
    filters: QueryFilters = Field(default_factory=QueryFilters)
    variants: list[QueryVariant] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_weights(self) -> ProcessedQuery:
        if abs((self.dense_weight + self.sparse_weight) - 1.0) > 1e-6:
            raise ValueError("dense_weight and sparse_weight must sum to 1.0")
        return self
