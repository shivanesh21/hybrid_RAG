from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hybrid_rag import query_cli


def write_config(tmp_path: Path, content: str = "") -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def test_query_cli_help_lists_entry_point() -> None:
    help_text = query_cli.build_parser().format_help()
    assert "hybrid-rag-query" in help_text
    assert "--history-file" in help_text
    assert "--json" in help_text


def test_query_cli_json_output(tmp_path: Path, capsys: Any) -> None:
    config = write_config(tmp_path)
    assert (
        query_cli.main(["What", "is", "hybrid", "retrieval?", "--config", str(config), "--json"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["standalone_query"] == "What is hybrid retrieval?"
    assert payload["dense_query_text"] == "What is hybrid retrieval?"
    assert payload["sparse_query_text"] == "What is hybrid retrieval?"
    assert payload["language"] == "en"
    assert payload["query_type"] == "natural"
    assert payload["dense_weight"] == 0.55
    assert payload["sparse_weight"] == 0.45
    assert payload["filters"] == {
        "doc_ids": [],
        "doc_titles": [],
        "source_types": [],
        "tags": [],
        "date_from": None,
        "date_to": None,
    }
    assert payload["variants"] == []
    assert payload["warnings"] == []


def test_query_cli_plain_output(tmp_path: Path, capsys: Any) -> None:
    config = write_config(tmp_path)
    assert query_cli.main(['Explain "reciprocal rank fusion"', "--config", str(config)]) == 0
    output = capsys.readouterr().out
    assert 'standalone_query: Explain "reciprocal rank fusion"' in output
    assert "language: en" in output
    assert "query_type: keyword" in output
    assert "weights: dense=" in output
    assert "sparse=" in output
    assert "filters: {}" in output


def test_query_cli_filter_flags(tmp_path: Path, capsys: Any) -> None:
    config = write_config(tmp_path)
    assert (
        query_cli.main(
            [
                "tag:inline explain",
                "--config",
                str(config),
                "--tag",
                "rag",
                "--document",
                "Manual",
                "--doc-id",
                "doc_1",
                "--source-type",
                "pdf",
                "--date-from",
                "2023-01-01",
                "--date-to",
                "2023-12-31",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["standalone_query"] == "explain"
    assert payload["filters"]["tags"] == ["inline", "rag"]
    assert payload["filters"]["doc_titles"] == ["Manual"]
    assert payload["filters"]["doc_ids"] == ["doc_1"]
    assert payload["filters"]["source_types"] == ["pdf"]
    assert payload["filters"]["date_from"] == "2023-01-01T00:00:00Z"
    assert payload["filters"]["date_to"] == "2023-12-31T00:00:00Z"


def test_query_cli_history_file_warns_without_llm(tmp_path: Path, capsys: Any) -> None:
    config = write_config(tmp_path)
    history_file = tmp_path / "history.json"
    history_file.write_text(
        json.dumps(
            [
                {"role": "user", "content": "Tell me about Qdrant."},
                {"role": "assistant", "content": "Qdrant is a vector database."},
            ]
        ),
        encoding="utf-8",
    )
    assert (
        query_cli.main(
            [
                "what about its limits?",
                "--config",
                str(config),
                "--history-file",
                str(history_file),
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["warnings"]
    assert "no LLM configured" in payload["warnings"][0]


def test_query_cli_history_flag_validation(tmp_path: Path, capsys: Any) -> None:
    config = write_config(tmp_path)
    assert query_cli.main(["query", "--config", str(config), "--history", "bad"]) == 1
    assert "ROLE:TEXT" in capsys.readouterr().err

    assert query_cli.main(["query", "--config", str(config), "--history", "user:hello"]) == 0
    assert "no LLM configured" in capsys.readouterr().out


def test_query_cli_bad_history_file_returns_nonzero(tmp_path: Path, capsys: Any) -> None:
    config = write_config(tmp_path)
    history_file = tmp_path / "history.json"
    history_file.write_text("{}", encoding="utf-8")
    assert (
        query_cli.main(["query", "--config", str(config), "--history-file", str(history_file)]) == 1
    )
    assert "JSON list" in capsys.readouterr().err

    assert (
        query_cli.main(
            ["query", "--config", str(config), "--history-file", str(tmp_path / "missing")]
        )
        == 1
    )
    assert "History file not found" in capsys.readouterr().err


def test_query_cli_empty_query_returns_nonzero(tmp_path: Path, capsys: Any) -> None:
    config = write_config(tmp_path)
    assert query_cli.main(["   ", "--config", str(config)]) == 1
    assert "empty" in capsys.readouterr().err


def test_query_cli_bad_config_returns_nonzero(tmp_path: Path, capsys: Any) -> None:
    assert query_cli.main(["query", "--config", str(tmp_path / "missing.yaml")]) == 1
    assert "Config not found" in capsys.readouterr().err
