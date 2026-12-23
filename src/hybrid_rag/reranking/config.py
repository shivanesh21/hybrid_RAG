"""Re-ranking configuration.

Values can be supplied in the ``reranking`` section of ``config.yaml`` or via
environment variables using the ``HYBRID_RAG_RERANK_`` prefix, for example::

    HYBRID_RAG_RERANK_TOP_K=8
    HYBRID_RAG_RERANK_DEVICE=cuda
    HYBRID_RAG_RERANK_SCORE_THRESHOLD=0.25
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from hybrid_rag.yaml_settings import load_settings_section

DEFAULT_GPU_MODEL = "BAAI/bge-reranker-base"
DEFAULT_CPU_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankSettings(BaseSettings):
    """Cross-encoder model, batch, truncation and abstention settings."""

    model_config = SettingsConfigDict(
        env_prefix="HYBRID_RAG_RERANK_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    enabled: bool = True
    candidate_limit: int = Field(default=30, ge=1, le=200)
    top_k: int = Field(default=6, ge=1, le=100)
    device: str = Field(
        default="auto",
        description="'auto' selects CUDA when available, otherwise CPU.",
    )
    gpu_model_name: str = DEFAULT_GPU_MODEL
    cpu_model_name: str = DEFAULT_CPU_MODEL
    model_name: str | None = Field(
        default=None,
        description="Optional explicit cross-encoder model overriding GPU/CPU presets.",
    )
    truncate_tokens: int = Field(
        default=512,
        ge=32,
        le=8192,
        description="Maximum query+chunk token length passed to the cross-encoder.",
    )
    batch_size: int = Field(default=16, ge=1, le=256)
    score_threshold: float = Field(
        default=0.0,
        description="Best rerank score below this value marks retrieval low confidence.",
    )
    warm_up_on_start: bool = True
    max_workers: int = Field(default=1, ge=1, le=16)

    @model_validator(mode="after")
    def _validate_top_k(self) -> RerankSettings:
        if self.top_k > self.candidate_limit:
            raise ValueError("top_k must be less than or equal to candidate_limit")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> RerankSettings:
        """Load reranking settings from ``path``; the file must exist."""

        return load_settings_section(cls, "reranking", path)


def load_rerank_settings(path: str | Path | None = None) -> RerankSettings:
    """Load reranking settings from ``config.yaml`` or model defaults."""

    return load_settings_section(RerankSettings, "reranking", path)
