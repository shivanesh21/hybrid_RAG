from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from hybrid_rag.chunking import ChunkingSettings, load_chunking_settings


def test_default_settings_match_requirements() -> None:
    settings = ChunkingSettings()
    assert settings.chunk_size == 400
    assert settings.overlap == 60
    assert settings.min_chunk_tokens == 50
    assert settings.use_parent_child is False
    assert settings.parent_chunk_size == 800
    assert settings.child_chunk_size == 200


def test_load_chunking_settings_from_project_config() -> None:
    config = Path(__file__).resolve().parents[1] / "config.yaml"
    settings = load_chunking_settings(config)
    assert settings.chunk_size == 400
    assert settings.overlap == 60
    assert settings.min_chunk_tokens == 50
    assert settings.use_parent_child is False


def test_load_chunking_settings_reads_yaml_section(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "ingestion:\n"
        "  max_file_size_bytes: 1024\n"
        "chunking:\n"
        "  chunk_size: 320\n"
        "  overlap: 48\n"
        "  min_chunk_tokens: 40\n"
        "  use_parent_child: true\n"
        "  child_chunk_size: 160\n",
        encoding="utf-8",
    )
    settings = load_chunking_settings(path)
    assert settings.chunk_size == 320
    assert settings.overlap == 48
    assert settings.min_chunk_tokens == 40
    assert settings.use_parent_child is True
    assert settings.child_chunk_size == 160


def test_load_chunking_settings_accepts_flat_yaml(tmp_path: Path) -> None:
    path = tmp_path / "chunking.yaml"
    path.write_text("chunk_size: 350\noverlap: 50\n", encoding="utf-8")
    settings = ChunkingSettings.from_yaml(path)
    assert settings.chunk_size == 350
    assert settings.overlap == 50


def test_load_chunking_settings_empty_yaml_returns_defaults(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    assert load_chunking_settings(path) == ChunkingSettings()


def test_explicit_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Chunking config not found"):
        load_chunking_settings(tmp_path / "missing.yaml")


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="overlap must be smaller"):
        ChunkingSettings(chunk_size=100, overlap=100)


def test_min_chunk_tokens_cannot_exceed_chunk_size() -> None:
    with pytest.raises(ValidationError, match="min_chunk_tokens"):
        ChunkingSettings(chunk_size=100, overlap=10, min_chunk_tokens=120)


def test_parent_child_size_validation() -> None:
    with pytest.raises(ValidationError, match="child_chunk_size must not exceed"):
        ChunkingSettings(
            use_parent_child=True,
            parent_chunk_size=200,
            child_chunk_size=300,
            min_chunk_tokens=20,
        )
    with pytest.raises(ValidationError, match="child_overlap"):
        ChunkingSettings(
            use_parent_child=True,
            child_chunk_size=100,
            child_overlap=100,
            min_chunk_tokens=20,
        )
