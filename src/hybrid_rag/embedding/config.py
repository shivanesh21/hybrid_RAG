"""Embedding model settings.

Values can be supplied in the ``embedding`` section of ``config.yaml`` or via
environment variables using the ``HYBRID_RAG_EMBED_`` prefix, for example::

    HYBRID_RAG_EMBED_DEVICE=cuda
    HYBRID_RAG_EMBED_DENSE_BATCH_SIZE=64
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from hybrid_rag.yaml_settings import load_settings_section

DEFAULT_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingSettings(BaseSettings):
    """Models, batching and device configuration for dense/sparse embeddings."""

    model_config = SettingsConfigDict(
        env_prefix="HYBRID_RAG_EMBED_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    dense_model_name: str = "BAAI/bge-base-en-v1.5"
    sparse_model_name: str = "Qdrant/bm25"
    query_prefix: str = DEFAULT_QUERY_PREFIX
    device: str = Field(
        default="auto",
        description="'auto' selects CUDA when available, otherwise CPU.",
    )
    dense_batch_size: int = Field(
        default=32,
        ge=1,
        le=512,
        description="Chunks encoded per BGE batch (32-64 recommended).",
    )
    sparse_batch_size: int = Field(default=64, ge=1, le=512)

    @classmethod
    def from_yaml(cls, path: str | Path) -> EmbeddingSettings:
        """Load embedding settings from ``path``; the file must exist."""

        return load_settings_section(cls, "embedding", path)


def load_embedding_settings(path: str | Path | None = None) -> EmbeddingSettings:
    """Load embedding settings from ``config.yaml`` or model defaults."""

    return load_settings_section(EmbeddingSettings, "embedding", path)
