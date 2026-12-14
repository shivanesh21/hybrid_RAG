from __future__ import annotations

from pathlib import Path

from hybrid_rag.ingestion import IngestionService


def test_text_loader_recovers_headings_lists_and_code(
    service: IngestionService, tmp_path: Path
) -> None:
    path = tmp_path / "notes.txt"
    path.write_text(
        "Main Title\n"
        "==========\n\n"
        "A paragraph that\n"
        "wraps across lines.\n\n"
        "# Second\n\n"
        "- one\n"
        "- two\n"
        "  continuation\n\n"
        "```\n"
        "print('hello')\n"
        "```\n",
        encoding="utf-8",
    )
    result = service.ingest_path(path)
    assert [block.block_type for block in result.blocks] == [
        "heading",
        "paragraph",
        "heading",
        "list",
        "code",
    ]
    assert result.blocks[0].heading_path == ["Main Title"]
    assert result.blocks[1].text == "A paragraph that wraps across lines."
    assert result.blocks[3].text == "- one\n- two\n  continuation"
    assert result.blocks[4].text == "print('hello')"


def test_text_loader_decodes_cp1252(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "legacy.txt"
    path.write_bytes("Caf\xe9 and na\xefve.".encode("latin-1"))
    result = service.ingest_path(path)
    assert result.blocks[0].text == "Café and naïve."
    assert any("fallback encoding" in warning for warning in result.warnings)


def test_empty_text_document(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    path.write_text("   \n\n", encoding="utf-8")
    result = service.ingest_path(path)
    assert result.status == "indexed"
    assert result.blocks == []
    assert result.document.page_count == 1
    assert any("no extractable text" in warning for warning in result.warnings)


def test_text_loader_keeps_utf16(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "utf16.txt"
    path.write_bytes("Unicode \u2013 works".encode("utf-16"))
    result = service.ingest_path(path)
    assert result.blocks[0].text == "Unicode \u2013 works"
