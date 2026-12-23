"""Generation settings.

Values can be supplied in the ``generation`` section of ``config.yaml`` or via
environment variables using the ``HYBRID_RAG_GENERATION_`` prefix, for example::

    HYBRID_RAG_GENERATION_LLM_BASE_URL=http://localhost:11434/v1
    HYBRID_RAG_GENERATION_PRIMARY_MODEL=gpt-4o-mini
    HYBRID_RAG_GENERATION_FALLBACK_MODEL=gpt-4.1-mini
    HYBRID_RAG_GENERATION_TEMPERATURE=0.1
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from hybrid_rag.yaml_settings import load_settings_section


class GenerationSettings(BaseSettings):
    """Grounded-answer generation, streaming, retry and fallback settings."""

    model_config = SettingsConfigDict(
        env_prefix="HYBRID_RAG_GENERATION_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Model endpoint ---------------------------------------------------------
    llm_base_url: str | None = Field(
        default=None,
        description="OpenAI-compatible API base URL, e.g. http://localhost:11434/v1.",
    )
    llm_api_key: str | None = Field(default=None, description="Optional API key.")
    primary_model: str = Field(default="gpt-4o-mini", min_length=1)
    fallback_model: str | None = Field(
        default="gpt-4.1-mini",
        description="Secondary model tried after the primary fails; null disables fallback.",
    )

    # Decoding ---------------------------------------------------------------
    temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=0.2,
        description="Low temperature for grounded generation (0-0.2).",
    )
    max_tokens: int = Field(default=700, ge=32, le=8192)

    # Conversation continuity ------------------------------------------------
    max_history_turns: int = Field(
        default=3,
        ge=0,
        le=20,
        description="Recent user/assistant turns included before the final question.",
    )

    # Grounding and abstention ----------------------------------------------
    min_relevance_score: float | None = Field(
        default=None,
        description=(
            "Optional passage relevance threshold. When set, passages scoring "
            "below it are dropped and no passing passage triggers abstention."
        ),
    )
    closest_sources_limit: int = Field(default=3, ge=0, le=20)
    abstain_message: str = Field(
        default="I couldn\u2019t find this in the uploaded documents.",
        min_length=1,
    )

    # Reliability ------------------------------------------------------------
    timeout_seconds: float = Field(default=30.0, ge=1.0, le=300.0)
    max_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Extra attempts after the first failed request per model.",
    )
    retry_base_delay: float = Field(default=0.5, ge=0.0, le=60.0)
    retry_max_delay: float = Field(default=8.0, ge=0.0, le=300.0)

    @classmethod
    def from_yaml(cls, path: str | Path) -> GenerationSettings:
        """Load generation settings from ``path``; the file must exist."""

        return load_settings_section(cls, "generation", path)


def load_generation_settings(path: str | Path | None = None) -> GenerationSettings:
    """Load generation settings from ``config.yaml`` or model defaults."""

    return load_settings_section(GenerationSettings, "generation", path)
