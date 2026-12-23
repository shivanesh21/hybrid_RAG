"""FastAPI serving configuration for Module 9.

Values can be supplied in the ``api`` section of ``config.yaml`` or via
environment variables using the ``HYBRID_RAG_API_`` prefix, for example::

    HYBRID_RAG_API_KEYS=secret-one,secret-two
    HYBRID_RAG_API_RATE_LIMIT_REQUESTS=120
    HYBRID_RAG_API_CORS_ORIGINS=https://app.example.com

``HYBRID_RAG_API_API_KEYS`` and ``HYBRID_RAG_API_API_KEY`` are also accepted
for symmetry with the other settings sections.  A ``.env`` file is loaded
automatically; environment variables take precedence over ``config.yaml``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from hybrid_rag.yaml_settings import load_settings_section

StringList = Annotated[list[str], NoDecode]


def _parse_string_list(value: Any) -> Any:
    """Accept a YAML/JSON list or a comma-separated environment string."""

    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return []
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError("expected a JSON list of strings")
        return parsed
    return [part.strip() for part in text.split(",") if part.strip()]


class APISettings(BaseSettings):
    """Server, upload, CORS, authentication and rate-limit settings."""

    model_config = SettingsConfigDict(
        env_prefix="HYBRID_RAG_API_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Server ------------------------------------------------------------------
    host: str = Field(default="0.0.0.0", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = Field(default="info", min_length=1)
    docs_enabled: bool = True

    # Uploads -----------------------------------------------------------------
    upload_dir: Path = Path("data/uploads")
    max_upload_size_bytes: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Maximum accepted upload in bytes. When unset, the ingestion "
            "max_file_size_bytes limit is used."
        ),
    )

    # Authentication and per-key rate limiting --------------------------------
    api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "api_key",
            "HYBRID_RAG_API_KEY",
            "HYBRID_RAG_API_API_KEY",
        ),
        description="Optional single API key; equivalent to one api_keys entry.",
    )
    api_keys: StringList = Field(
        default_factory=list,
        validation_alias=AliasChoices(
            "api_keys",
            "HYBRID_RAG_API_KEYS",
            "HYBRID_RAG_API_API_KEYS",
        ),
        description="Optional API keys. Empty disables authentication.",
    )
    rate_limit_enabled: bool = True
    rate_limit_requests: int = Field(default=60, ge=1)
    rate_limit_window_seconds: float = Field(default=60.0, ge=0.1, le=86400.0)

    # CORS --------------------------------------------------------------------
    cors_origins: StringList = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://localhost:5173",
        ]
    )
    cors_allow_credentials: bool = True
    cors_allow_methods: StringList = Field(default_factory=lambda: ["*"])
    cors_allow_headers: StringList = Field(default_factory=lambda: ["*"])

    @field_validator(
        "api_keys", "cors_origins", "cors_allow_methods", "cors_allow_headers", mode="before"
    )
    @classmethod
    def _coerce_string_list(cls, value: Any) -> Any:
        return _parse_string_list(value)

    @field_validator("api_keys")
    @classmethod
    def _clean_api_keys(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for value in values:
            key = str(value).strip()
            if key and key not in seen:
                seen.add(key)
                cleaned.append(key)
        return cleaned

    @field_validator("api_key")
    @classmethod
    def _clean_api_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("cors_origins", "cors_allow_methods", "cors_allow_headers")
    @classmethod
    def _clean_entries(cls, values: list[str]) -> list[str]:
        return [text for item in values if (text := str(item).strip())]

    @property
    def active_api_keys(self) -> tuple[str, ...]:
        """All configured keys in stable order."""

        keys = list(self.api_keys)
        if self.api_key and self.api_key not in keys:
            keys.insert(0, self.api_key)
        return tuple(keys)

    @property
    def auth_enabled(self) -> bool:
        return bool(self.active_api_keys)

    @classmethod
    def from_yaml(cls, path: str | Path) -> APISettings:
        """Load API settings from ``path``; the file must exist."""

        return load_settings_section(cls, "api", path)


def load_api_settings(path: str | Path | None = None) -> APISettings:
    """Load API settings from ``config.yaml`` or model defaults."""

    return load_settings_section(APISettings, "api", path)
