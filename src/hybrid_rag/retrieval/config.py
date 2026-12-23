"""Hybrid retrieval configuration.

Values can be supplied in the ``retrieval`` section of ``config.yaml`` or via
environment variables using the ``HYBRID_RAG_RETRIEVAL_`` prefix, for example::

    HYBRID_RAG_RETRIEVAL_DENSE_TOP_K=50
    HYBRID_RAG_RETRIEVAL_FUSION_METHOD=weighted_rrf
    HYBRID_RAG_RETRIEVAL_MMR_ENABLED=true

Qdrant connection details and vector names are reused from Module 3's
:class:`hybrid_rag.indexing.config.IndexingSettings`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from hybrid_rag.yaml_settings import load_settings_section


class RetrievalSettings(BaseSettings):
    """Dense/sparse branch sizes, fusion method and post-processing."""

    model_config = SettingsConfigDict(
        env_prefix="HYBRID_RAG_RETRIEVAL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Candidate branches -----------------------------------------------------
    dense_top_k: int = Field(default=50, ge=1, le=1000)
    sparse_top_k: int = Field(default=50, ge=1, le=1000)

    # Fusion -----------------------------------------------------------------
    fusion_method: Literal["rrf", "weighted_rrf", "dense_only", "bm25_only"] = "rrf"
    rrf_k: int = Field(default=60, ge=0, le=1000)
    fusion_top_n: int = Field(default=30, ge=1, le=1000)
    dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    sparse_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    server_side_fusion: bool = Field(
        default=True,
        description="Use Qdrant Query API prefetch + FusionQuery(Fusion.RRF) when k=60.",
    )

    # Post-processing --------------------------------------------------------
    deduplicate: bool = True
    dedup_overlap_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    mmr_enabled: bool = False
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_weights(self) -> RetrievalSettings:
        if abs((self.dense_weight + self.sparse_weight) - 1.0) > 1e-6:
            raise ValueError("dense_weight and sparse_weight must sum to 1.0")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> RetrievalSettings:
        """Load retrieval settings from ``path``; the file must exist."""

        return load_settings_section(cls, "retrieval", path)


def load_retrieval_settings(path: str | Path | None = None) -> RetrievalSettings:
    """Load retrieval settings from ``config.yaml`` or model defaults."""

    return load_settings_section(RetrievalSettings, "retrieval", path)
