from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from hybrid_rag.embedding import EmbeddingSettings, load_embedding_settings
from hybrid_rag.indexing import IndexingSettings, load_indexing_settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_indexing_defaults_match_module3_requirements() -> None:
    settings = IndexingSettings()
    assert settings.qdrant_url == "http://localhost:6333"
    assert settings.collection_name == "docs"
    assert settings.dense_vector_name == "dense"
    assert settings.sparse_vector_name == "bm25"
    assert settings.vector_size == 768
    assert settings.index_batch_size == 64
    assert settings.max_attempts == 5
    assert settings.state_backend == "postgres"


def test_embedding_defaults_match_module3_requirements() -> None:
    settings = EmbeddingSettings()
    assert settings.dense_model_name == "BAAI/bge-base-en-v1.5"
    assert settings.sparse_model_name == "Qdrant/bm25"
    assert settings.dense_batch_size == 32
    assert settings.sparse_batch_size == 64
    assert settings.query_prefix == ("Represent this sentence for searching relevant passages: ")


def test_load_project_config_sections() -> None:
    indexing = load_indexing_settings(PROJECT_ROOT / "config.yaml")
    embedding = load_embedding_settings(PROJECT_ROOT / "config.yaml")

    assert indexing.collection_name == "docs"
    assert indexing.vector_size == 768
    assert indexing.state_backend == "postgres"
    assert embedding.dense_model_name == "BAAI/bge-base-en-v1.5"
    assert embedding.sparse_model_name == "Qdrant/bm25"
    assert embedding.device == "auto"


def test_load_sections_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "embedding:\n"
        "  dense_batch_size: 64\n"
        "  sparse_batch_size: 16\n"
        "indexing:\n"
        "  qdrant_url: http://qdrant:6333\n"
        "  collection_name: handbooks\n"
        "  index_batch_size: 32\n"
        "  state_backend: memory\n",
        encoding="utf-8",
    )

    embedding = load_embedding_settings(path)
    indexing = load_indexing_settings(path)

    assert embedding.dense_batch_size == 64
    assert embedding.sparse_batch_size == 16
    assert indexing.qdrant_url == "http://qdrant:6333"
    assert indexing.collection_name == "handbooks"
    assert indexing.index_batch_size == 32
    assert indexing.state_backend == "memory"


def test_flat_yaml_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "indexing.yaml"
    path.write_text("collection_name: flat\nvector_size: 384\n", encoding="utf-8")
    settings = IndexingSettings.from_yaml(path)
    assert settings.collection_name == "flat"
    assert settings.vector_size == 384


def test_environment_overrides_yaml(tmp_path: Path, monkeypatch: Any) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "indexing:\n"
        "  collection_name: from-file\n"
        "  index_batch_size: 32\n"
        "embedding:\n"
        "  dense_batch_size: 16\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HYBRID_RAG_INDEX_COLLECTION_NAME", "from-env")
    monkeypatch.setenv("HYBRID_RAG_INDEX_INDEX_BATCH_SIZE", "8")
    monkeypatch.setenv("HYBRID_RAG_EMBED_DENSE_BATCH_SIZE", "4")

    indexing = load_indexing_settings(path)
    embedding = load_embedding_settings(path)

    assert indexing.collection_name == "from-env"
    assert indexing.index_batch_size == 8
    assert embedding.dense_batch_size == 4


def test_empty_yaml_returns_defaults(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    assert load_indexing_settings(path) == IndexingSettings()
    assert load_embedding_settings(path) == EmbeddingSettings()


def test_explicit_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Config not found"):
        load_indexing_settings(tmp_path / "missing.yaml")
    with pytest.raises(FileNotFoundError, match="Config not found"):
        load_embedding_settings(tmp_path / "missing.yaml")


def test_invalid_batch_size_is_rejected() -> None:
    with pytest.raises(ValidationError):
        IndexingSettings(index_batch_size=0)


def test_invalid_section_must_be_mapping(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("indexing: not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_indexing_settings(path)
