"""Public models returned by Module 7 context assembly."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ContextPassage(BaseModel):
    """One passage included in the assembled context."""

    model_config = ConfigDict(extra="forbid")

    tag: str
    citation_number: int = Field(ge=1)
    chunk_id: str
    point_id: str
    doc_id: str
    doc_title: str = ""
    source: str = ""
    source_filename: str = ""
    page: int | None = None
    heading_path: list[str] = Field(default_factory=list)
    heading: str = ""
    text: str
    rendered: str
    token_count: int = Field(ge=0)
    relevance_rank: int = Field(ge=1)
    relevance_score: float | None = None
    replaced_child_ids: list[str] = Field(default_factory=list)


class CitationEntry(BaseModel):
    """Citation-map entry for one stable ``[n]`` tag."""

    model_config = ConfigDict(extra="forbid")

    tag: str
    chunk_id: str
    doc_id: str
    page: int | None = None
    snippet: str
    source_filename: str = ""
    heading: str = ""


class AssembledContext(BaseModel):
    """Budgeted, cited context ready for generation."""

    model_config = ConfigDict(extra="forbid")

    query: str = ""
    context_text: str = ""
    passages: list[ContextPassage] = Field(default_factory=list)
    citation_map: dict[str, CitationEntry] = Field(default_factory=dict)
    used_tokens: int = Field(default=0, ge=0)
    token_budget: int = Field(default=3000, ge=1)
    remaining_tokens: int = Field(default=0, ge=0)
    order_mode: str = "relevance"
    parent_expansion: bool = True
    parent_replacements: int = Field(default=0, ge=0)
    deduplicated: int = Field(default=0, ge=0)
    dropped_for_budget: int = Field(default=0, ge=0)
    low_confidence: bool | None = None
    warnings: list[str] = Field(default_factory=list)
