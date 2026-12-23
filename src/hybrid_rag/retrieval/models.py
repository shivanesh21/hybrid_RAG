"""Public models returned by Module 5 hybrid retrieval."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field

SEMANTIC_LABEL = "semantic"
KEYWORD_LABEL = "keyword"


class RetrievalCandidate(BaseModel):
    """One fused chunk candidate with per-ranker ranks and scores."""

    model_config = ConfigDict(extra="forbid")

    point_id: str
    text: str = ""
    doc_id: str = ""
    doc_title: str = ""
    source: str | None = None
    parent_id: str | None = None
    chunk_role: str | None = None
    page_start: int | None = None
    heading_path: list[str] = Field(default_factory=list)
    source_type: str | None = None
    tags: list[str] = Field(default_factory=list)
    created_at: str | None = None
    chunk_index: int | None = None
    payload: dict[str, Any] = Field(default_factory=dict)

    # Raw per-ranker scores and 1-based ranks (None when the branch missed it).
    dense_score: float | None = None
    sparse_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None

    # Fused RRF score (or the single branch score for *_only methods).
    fused_score: float = 0.0

    # Human-readable match labels, e.g. ["keyword", "semantic"].
    labels: list[str] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def match_label(self) -> str:
        """Combined label such as ``"keyword + semantic"``."""

        return " + ".join(self.labels)


class RetrievalResult(BaseModel):
    """Fused top-N result returned by :class:`RetrievalService`."""

    model_config = ConfigDict(extra="forbid")

    query: str
    candidates: list[RetrievalCandidate] = Field(default_factory=list)
    dense_count: int = Field(default=0, ge=0)
    sparse_count: int = Field(default=0, ge=0)
    fusion_method: str = "rrf"
    rrf_k: int = 60
    fusion_top_n: int = 30
    server_side_fusion: bool = False
    deduplicated: int = Field(default=0, ge=0)
    mmr_applied: bool = False
    warnings: list[str] = Field(default_factory=list)
