"""Public data contracts for ingestion.

The central contract is :class:`RawBlock`, a normalized, provenance-carrying
unit of text.  Every loader returns a list of these blocks, which later
pipelines can chunk and index without needing to know the source format.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

BlockType = Literal["heading", "paragraph", "table", "list", "code"]
IngestionStatus = Literal["indexed", "duplicate"]

BBox = tuple[float, float, float, float]


class RawBlock(BaseModel):
    """A clean text block with enough provenance for grounded citations."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    page: int = Field(ge=1, description="1-based page number; non-paginated formats use 1.")
    block_type: BlockType
    heading_path: list[str] = Field(
        default_factory=list,
        description="Hierarchical headings leading to this block, outermost first.",
    )
    text: str
    bbox: BBox | None = Field(
        default=None,
        description="PDF bounding box in points: (x0, y0, x1, y1), top-left origin.",
    )

    @field_validator("bbox")
    @classmethod
    def _validate_bbox(cls, value: BBox | None) -> BBox | None:
        if value is None:
            return value
        x0, y0, x1, y1 = value
        if x1 < x0 or y1 < y0:
            raise ValueError("bbox must be ordered as (x0, y0, x1, y1)")
        return value


class DocumentInfo(BaseModel):
    """Metadata recorded once per successfully ingested document."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source: str
    mime_type: str
    size_bytes: int = Field(ge=0)
    page_count: int = Field(ge=0)
    created_at: datetime


class IngestionResult(BaseModel):
    """Result returned by :class:`IngestionService` for one source."""

    model_config = ConfigDict(extra="forbid")

    status: IngestionStatus
    document: DocumentInfo
    blocks: list[RawBlock] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    duplicate_of: str | None = Field(
        default=None,
        description="Existing document id when status is 'duplicate'.",
    )
