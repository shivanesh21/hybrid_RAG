"""Public data contract for retrieval chunks."""

from __future__ import annotations

from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Chunk(BaseModel):
    """A retrieval-ready unit derived from one or more :class:`RawBlock` objects."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    doc_title: str = ""
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    heading_path: list[str] = Field(default_factory=list)
    text: str = Field(min_length=1)
    embed_text: str = Field(
        min_length=1,
        description="Chunk text prefixed with its heading breadcrumb for embedding.",
    )
    token_count: int = Field(ge=0)
    chunk_index: int = Field(ge=0)
    parent_id: str | None = Field(
        default=None,
        description="Parent chunk id when parent-child chunking is enabled.",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_page_span(self) -> Self:
        if self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start")
        return self
