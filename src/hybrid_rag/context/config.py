"""Context assembly configuration.

Values can be supplied in the ``context`` section of ``config.yaml`` or via
environment variables using the ``HYBRID_RAG_CONTEXT_`` prefix, for example::

    HYBRID_RAG_CONTEXT_TOKEN_BUDGET=3000
    HYBRID_RAG_CONTEXT_ORDER_MODE=document_page
    HYBRID_RAG_CONTEXT_USE_PARENT_CHILD=true

Qdrant connection details for loading parent sections are reused from
Module 3's :class:`hybrid_rag.indexing.config.IndexingSettings`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from hybrid_rag.yaml_settings import load_settings_section


class ContextSettings(BaseSettings):
    """Token budget, ordering and parent-child expansion settings."""

    model_config = SettingsConfigDict(
        env_prefix="HYBRID_RAG_CONTEXT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    token_budget: int = Field(
        default=3000,
        ge=1,
        le=128000,
        description="Maximum approximate tokens in the assembled context.",
    )
    order_mode: Literal["relevance", "document_page"] = Field(
        default="relevance",
        description=(
            "'relevance' keeps ranked order; 'document_page' groups passages by "
            "document and orders pages ascending within each document."
        ),
    )
    use_parent_child: bool = Field(
        default=True,
        description="Replace child chunks with unique parent sections when parent_id exists.",
    )
    snippet_chars: int = Field(
        default=160,
        ge=16,
        le=1000,
        description="Maximum characters for citation_map UI snippets.",
    )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ContextSettings:
        """Load context settings from ``path``; the file must exist."""

        return load_settings_section(cls, "context", path)


def load_context_settings(path: str | Path | None = None) -> ContextSettings:
    """Load context settings from ``config.yaml`` or model defaults."""

    return load_settings_section(ContextSettings, "context", path)
