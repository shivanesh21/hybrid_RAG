"""Indexing configuration.

Values can be supplied in the ``indexing`` section of ``config.yaml`` or via
environment variables using the ``HYBRID_RAG_INDEX_`` prefix, for example::

    HYBRID_RAG_INDEX_QDRANT_URL=http://localhost:6333
    HYBRID_RAG_INDEX_POSTGRES_DSN=postgresql://user:pass@localhost:5432/hybrid_rag
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from hybrid_rag.yaml_settings import load_settings_section


class IndexingSettings(BaseSettings):
    """Qdrant, batching, retry and job-tracking configuration."""

    model_config = SettingsConfigDict(
        env_prefix="HYBRID_RAG_INDEX_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Qdrant -----------------------------------------------------------------
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_timeout_seconds: float = Field(default=60.0, ge=1.0, le=600.0)
    collection_name: str = "docs"
    dense_vector_name: str = "dense"
    sparse_vector_name: str = "bm25"
    vector_size: int = Field(default=768, ge=1)

    # Batching and retry -----------------------------------------------------
    index_batch_size: int = Field(
        default=64,
        ge=1,
        le=1024,
        description="Points sent per Qdrant upsert batch.",
    )
    max_attempts: int = Field(default=5, ge=1, le=20)
    retry_base_delay: float = Field(default=0.5, ge=0.0, le=60.0)
    retry_max_delay: float = Field(default=8.0, ge=0.0, le=300.0)

    # Job and document-state tracking ---------------------------------------
    state_backend: Literal["postgres", "memory"] = Field(
        default="postgres",
        description="Durable PostgreSQL tracking or in-memory tracking for tests.",
    )
    postgres_dsn: str = "postgresql://hybrid_rag:hybrid_rag@localhost:5432/hybrid_rag"

    @classmethod
    def from_yaml(cls, path: str | Path) -> IndexingSettings:
        """Load indexing settings from ``path``; the file must exist."""

        return load_settings_section(cls, "indexing", path)


def load_indexing_settings(path: str | Path | None = None) -> IndexingSettings:
    """Load indexing settings from ``config.yaml`` or model defaults."""

    return load_settings_section(IndexingSettings, "indexing", path)
