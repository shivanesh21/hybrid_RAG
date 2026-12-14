from __future__ import annotations

import json
from pathlib import Path

from hybrid_rag.chunk_cli import main


def test_chunk_cli_json_output(tmp_path: Path, capsys: object) -> None:
    source = tmp_path / "cli.txt"
    source.write_text("# Title\n\nBody sentence.", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(
        "chunking:\n  chunk_size: 100\n  overlap: 10\n  min_chunk_tokens: 1\n",
        encoding="utf-8",
    )

    assert main([str(source), "--no-dedup", "--config", str(config), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert len(payload) == 1
    assert payload[0]["doc_title"] == "Title"
    assert payload[0]["text"] == "Body sentence."
    assert payload[0]["embed_text"] == "Title: Body sentence."
    assert payload[0]["chunk_index"] == 0


def test_chunk_cli_missing_file_returns_nonzero(tmp_path: Path, capsys: object) -> None:
    assert main([str(tmp_path / "missing.txt"), "--no-dedup"]) == 1
    assert "error:" in capsys.readouterr().err  # type: ignore[attr-defined]


def test_chunk_cli_bad_config_returns_nonzero(tmp_path: Path, capsys: object) -> None:
    source = tmp_path / "cli.txt"
    source.write_text("Body.", encoding="utf-8")
    assert main([str(source), "--no-dedup", "--config", str(tmp_path / "nope.yaml")]) == 1
    assert "Chunking config not found" in capsys.readouterr().err  # type: ignore[attr-defined]
