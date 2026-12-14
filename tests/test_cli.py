from __future__ import annotations

import json
from pathlib import Path

from hybrid_rag.cli import main


def test_cli_summary(tmp_path: Path, capsys: object) -> None:
    path = tmp_path / "cli.txt"
    path.write_text("Hello from CLI", encoding="utf-8")
    assert main([str(path), "--no-dedup"]) == 0
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "status: indexed" in output
    assert "blocks: 1" in output
    assert "Hello from CLI" in output


def test_cli_json(tmp_path: Path, capsys: object) -> None:
    path = tmp_path / "cli.json.txt"
    path.write_text("JSON output", encoding="utf-8")
    assert main([str(path), "--no-dedup", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert payload["status"] == "indexed"
    assert payload["blocks"][0]["text"] == "JSON output"


def test_cli_missing_file_returns_nonzero(tmp_path: Path, capsys: object) -> None:
    assert main([str(tmp_path / "missing.txt"), "--no-dedup"]) == 1
    assert "error:" in capsys.readouterr().err  # type: ignore[attr-defined]
