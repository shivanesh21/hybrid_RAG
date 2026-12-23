from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from hybrid_rag.retrieval import RetrievalSettings, load_retrieval_settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_retrieval_defaults_match_module5_requirements() -> None:
    settings = RetrievalSettings()
    assert settings.dense_top_k == 50
    assert settings.sparse_top_k == 50
    assert settings.fusion_method == "rrf"
    assert settings.rrf_k == 60
    assert settings.fusion_top_n == 30
    assert settings.dense_weight == 0.6
    assert settings.sparse_weight == 0.4
    assert settings.server_side_fusion is True
    assert settings.deduplicate is True
    assert settings.dedup_overlap_threshold == 0.8
    assert settings.mmr_enabled is False
    assert settings.mmr_lambda == 0.7


def test_load_project_config_retrieval_section() -> None:
    settings = load_retrieval_settings(PROJECT_ROOT / "config.yaml")
    assert settings.dense_top_k == 50
    assert settings.sparse_top_k == 50
    assert settings.fusion_method == "rrf"
    assert settings.rrf_k == 60
    assert settings.fusion_top_n == 30
    assert settings.dense_weight == 0.6
    assert settings.sparse_weight == 0.4
    assert settings.server_side_fusion is True
    assert settings.mmr_enabled is False


def test_load_retrieval_settings_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "retrieval:\n"
        "  dense_top_k: 20\n"
        "  sparse_top_k: 25\n"
        "  fusion_method: weighted_rrf\n"
        "  rrf_k: 30\n"
        "  fusion_top_n: 10\n"
        "  dense_weight: 0.7\n"
        "  sparse_weight: 0.3\n"
        "  mmr_enabled: true\n",
        encoding="utf-8",
    )
    settings = load_retrieval_settings(path)
    assert settings.dense_top_k == 20
    assert settings.sparse_top_k == 25
    assert settings.fusion_method == "weighted_rrf"
    assert settings.rrf_k == 30
    assert settings.fusion_top_n == 10
    assert settings.dense_weight == 0.7
    assert settings.sparse_weight == 0.3
    assert settings.mmr_enabled is True


def test_flat_yaml_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "retrieval.yaml"
    path.write_text("fusion_method: dense_only\ndense_top_k: 12\n", encoding="utf-8")
    settings = RetrievalSettings.from_yaml(path)
    assert settings.fusion_method == "dense_only"
    assert settings.dense_top_k == 12


def test_environment_overrides_yaml(tmp_path: Path, monkeypatch: Any) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "retrieval:\n" "  fusion_method: rrf\n" "  dense_top_k: 20\n" "  sparse_top_k: 20\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HYBRID_RAG_RETRIEVAL_FUSION_METHOD", "bm25_only")
    monkeypatch.setenv("HYBRID_RAG_RETRIEVAL_DENSE_TOP_K", "10")
    monkeypatch.setenv("HYBRID_RAG_RETRIEVAL_SPARSE_TOP_K", "15")

    settings = load_retrieval_settings(path)
    assert settings.fusion_method == "bm25_only"
    assert settings.dense_top_k == 10
    assert settings.sparse_top_k == 15


def test_empty_yaml_returns_defaults(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    assert load_retrieval_settings(path) == RetrievalSettings()


def test_explicit_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Config not found"):
        load_retrieval_settings(tmp_path / "missing.yaml")


def test_invalid_retrieval_settings_are_rejected() -> None:
    with pytest.raises(ValidationError):
        RetrievalSettings(dense_top_k=0)
    with pytest.raises(ValidationError):
        RetrievalSettings(fusion_method="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RetrievalSettings(dense_weight=0.9, sparse_weight=0.9)
    with pytest.raises(ValidationError):
        RetrievalSettings(dedup_overlap_threshold=1.5)
    with pytest.raises(ValidationError):
        RetrievalSettings(rrf_k=-1)
