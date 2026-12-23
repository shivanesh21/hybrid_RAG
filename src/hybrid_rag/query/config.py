"""Query processing configuration.

Values can be supplied in the ``query`` section of ``config.yaml`` or via
environment variables using the ``HYBRID_RAG_QUERY_`` prefix, for example::

    HYBRID_RAG_QUERY_LLM_BASE_URL=http://localhost:11434/v1
    HYBRID_RAG_QUERY_EXPANSION_MODE=multi_query
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from hybrid_rag.yaml_settings import load_settings_section


class QuerySettings(BaseSettings):
    """Normalization, rewriting, expansion, filter and heuristic settings."""

    model_config = SettingsConfigDict(
        env_prefix="HYBRID_RAG_QUERY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Normalization ----------------------------------------------------------
    max_query_chars: int = Field(default=2000, ge=64, le=32000)
    language_detection_enabled: bool = True
    default_language: str = Field(default="en", min_length=2, max_length=16)

    # Conversation-aware rewriting ------------------------------------------
    rewrite_enabled: bool = True
    max_history_messages: int = Field(default=6, ge=1, le=50)
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = Field(default=20.0, ge=1.0, le=300.0)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    rewrite_max_tokens: int = Field(default=128, ge=16, le=2048)

    # Optional expansion -----------------------------------------------------
    expansion_mode: Literal["off", "multi_query", "hyde"] = "off"
    num_paraphrases: int = Field(default=3, ge=2, le=3)
    expansion_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    expansion_max_tokens: int = Field(default=256, ge=32, le=4096)
    rrf_k: int = Field(default=60, ge=0, le=1000)

    # Heuristics and filters ------------------------------------------------
    infer_filters: bool = True
    long_query_words: int = Field(default=12, ge=4, le=100)

    @field_validator("expansion_mode", mode="before")
    @classmethod
    def _coerce_yaml_boolean(cls, value: Any) -> Any:
        # YAML 1.1 parsers read an unquoted ``off`` as False.
        if value is False:
            return "off"
        if value is True:
            return "multi_query"
        return value

    @classmethod
    def from_yaml(cls, path: str | Path) -> QuerySettings:
        """Load query settings from ``path``; the file must exist."""

        return load_settings_section(cls, "query", path)


def load_query_settings(path: str | Path | None = None) -> QuerySettings:
    """Load query settings from ``config.yaml`` or model defaults."""

    return load_settings_section(QuerySettings, "query", path)
