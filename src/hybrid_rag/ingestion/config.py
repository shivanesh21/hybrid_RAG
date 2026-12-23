"""Configuration for ingestion and parsing.

All values can be overridden with environment variables using the
``HYBRID_RAG_INGEST_`` prefix, for example::

    HYBRID_RAG_INGEST_MAX_FILE_SIZE_BYTES=10485760
    HYBRID_RAG_INGEST_OCR_ENABLED=false
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from hybrid_rag.yaml_settings import load_settings_section


class IngestionSettings(BaseSettings):
    """Tunable limits and heuristics for the ingestion pipeline."""

    model_config = SettingsConfigDict(
        env_prefix="HYBRID_RAG_INGEST_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    max_file_size_bytes: int = Field(default=50 * 1024 * 1024, gt=0)
    registry_path: Path = Path("data/ingestion.db")

    # PDF layout heuristics -------------------------------------------------
    margin_zone_ratio: float = Field(
        default=0.12,
        ge=0.0,
        le=0.4,
        description="Top/bottom fraction searched for running headers and footers.",
    )
    repeated_line_page_threshold: float = Field(
        default=0.60,
        gt=0.0,
        le=1.0,
        description="A margin line is boilerplate when it occurs on this fraction of pages.",
    )
    heading_size_ratio: float = Field(
        default=1.15,
        gt=1.0,
        le=3.0,
        description="Minimum font-size ratio over body text for a heading candidate.",
    )
    max_heading_length: int = Field(default=200, gt=0)
    max_columns: int = Field(default=3, ge=1, le=6)
    column_detection_enabled: bool = True
    table_extraction_enabled: bool = True

    # OCR -------------------------------------------------------------------
    ocr_enabled: bool = True
    ocr_min_chars: int = Field(default=20, ge=0)
    ocr_dpi: int = Field(default=250, ge=72, le=600)
    ocr_language: str = "eng"

    # URL ingestion ---------------------------------------------------------
    url_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    url_max_redirects: int = Field(default=5, ge=0, le=10)
    allow_private_urls: bool = False
    url_user_agent: str = "hybrid-rag-ingest/0.1"

    @classmethod
    def from_yaml(cls, path: str | Path) -> IngestionSettings:
        """Load ingestion settings from ``path``; the file must exist."""

        return load_settings_section(cls, "ingestion", path)


def load_ingestion_settings(path: str | Path | None = None) -> IngestionSettings:
    """Load ingestion settings from ``config.yaml`` or model defaults."""

    return load_settings_section(IngestionSettings, "ingestion", path)
