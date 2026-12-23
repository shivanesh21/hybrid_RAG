from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from hybrid_rag.query import QuerySettings, load_query_settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_query_defaults() -> None:
    settings = QuerySettings()
    assert settings.max_query_chars == 2000
    assert settings.language_detection_enabled is True
    assert settings.default_language == "en"
    assert settings.rewrite_enabled is True
    assert settings.max_history_messages == 6
    assert settings.llm_base_url is None
    assert settings.expansion_mode == "off"
    assert settings.num_paraphrases == 3
    assert settings.rrf_k == 60
    assert settings.infer_filters is True
    assert settings.long_query_words == 12


def test_load_project_config_query_section() -> None:
    settings = load_query_settings(PROJECT_ROOT / "config.yaml")
    assert settings.max_query_chars == 2000
    assert settings.llm_base_url is None
    assert settings.expansion_mode == "off"
    assert settings.infer_filters is True
    assert settings.long_query_words == 12


def test_load_query_settings_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "query:\n"
        "  max_query_chars: 500\n"
        "  llm_base_url: http://localhost:11434/v1\n"
        "  expansion_mode: multi_query\n"
        "  num_paraphrases: 2\n"
        "  infer_filters: false\n",
        encoding="utf-8",
    )
    settings = load_query_settings(path)
    assert settings.max_query_chars == 500
    assert settings.llm_base_url == "http://localhost:11434/v1"
    assert settings.expansion_mode == "multi_query"
    assert settings.num_paraphrases == 2
    assert settings.infer_filters is False


def test_flat_yaml_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "query.yaml"
    path.write_text("expansion_mode: hyde\nlong_query_words: 20\n", encoding="utf-8")
    settings = QuerySettings.from_yaml(path)
    assert settings.expansion_mode == "hyde"
    assert settings.long_query_words == 20


def test_environment_overrides_yaml(tmp_path: Path, monkeypatch: Any) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "query:\n" "  llm_model: from-file\n" "  expansion_mode: off\n" "  num_paraphrases: 2\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HYBRID_RAG_QUERY_LLM_MODEL", "from-env")
    monkeypatch.setenv("HYBRID_RAG_QUERY_EXPANSION_MODE", "hyde")
    monkeypatch.setenv("HYBRID_RAG_QUERY_NUM_PARAPHRASES", "3")

    settings = load_query_settings(path)
    assert settings.llm_model == "from-env"
    assert settings.expansion_mode == "hyde"
    assert settings.num_paraphrases == 3


def test_empty_yaml_returns_defaults(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    assert load_query_settings(path) == QuerySettings()


def test_explicit_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Config not found"):
        load_query_settings(tmp_path / "missing.yaml")


def test_invalid_query_settings_are_rejected() -> None:
    with pytest.raises(ValidationError):
        QuerySettings(max_query_chars=10)
    with pytest.raises(ValidationError):
        QuerySettings(num_paraphrases=1)
    with pytest.raises(ValidationError):
        QuerySettings(expansion_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        QuerySettings(long_query_words=2)
