"""Chunking configuration, loaded from ``config.yaml``.

Only the ``chunking`` section of the file is used::

    chunking:
      chunk_size: 400
      overlap: 60
      min_chunk_tokens: 50
      use_parent_child: false

A flat file containing only the chunking keys is accepted as well.
"""

from __future__ import annotations

from pathlib import Path

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_CONFIG_PATH = Path("config.yaml")


class ChunkingSettings(BaseModel):
    """Tunable sizes and features for the chunking engine."""

    model_config = ConfigDict(extra="forbid")

    chunk_size: int = Field(
        default=400,
        ge=20,
        le=8000,
        description="Target token count for a retrieval chunk (roughly 300-500).",
    )
    overlap: int = Field(
        default=60,
        ge=0,
        description="Tokens repeated from the end of the previous chunk.",
    )
    min_chunk_tokens: int = Field(
        default=50,
        ge=0,
        description="Chunks smaller than this are merged into a neighbour.",
    )
    use_parent_child: bool = False
    parent_chunk_size: int = Field(default=800, ge=50, le=16000)
    parent_overlap: int = Field(default=0, ge=0)
    child_chunk_size: int = Field(default=200, ge=20, le=4000)
    child_overlap: int = Field(default=40, ge=0)
    breadcrumb_separator: str = Field(default=" > ", min_length=1)

    @model_validator(mode="after")
    def _validate_sizes(self) -> ChunkingSettings:
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        if self.min_chunk_tokens > self.chunk_size:
            raise ValueError("min_chunk_tokens must not exceed chunk_size")
        if self.use_parent_child:
            if self.parent_overlap >= self.parent_chunk_size:
                raise ValueError("parent_overlap must be smaller than parent_chunk_size")
            if self.child_overlap >= self.child_chunk_size:
                raise ValueError("child_overlap must be smaller than child_chunk_size")
            if self.child_chunk_size > self.parent_chunk_size:
                raise ValueError("child_chunk_size must not exceed parent_chunk_size")
            if self.min_chunk_tokens > self.child_chunk_size:
                raise ValueError("min_chunk_tokens must not exceed child_chunk_size")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> ChunkingSettings:
        """Load settings from ``path``; the file must exist."""

        return load_chunking_settings(path)


def load_chunking_settings(path: str | Path | None = None) -> ChunkingSettings:
    """Load chunking settings.

    ``path=None`` reads ``config.yaml`` from the current directory when it
    exists and otherwise returns defaults.  An explicit path must exist.
    """

    explicit = path is not None
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        if explicit:
            raise FileNotFoundError(f"Chunking config not found: {config_path}")
        return ChunkingSettings()

    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return ChunkingSettings()
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {config_path}")

    section = data.get("chunking")
    if section is None:
        # Accept a flat file that only contains chunking keys.
        section = {
            key: value for key, value in data.items() if key in ChunkingSettings.model_fields
        }
    if not isinstance(section, dict):
        raise ValueError("'chunking' must be a mapping")
    return ChunkingSettings.model_validate(section)
