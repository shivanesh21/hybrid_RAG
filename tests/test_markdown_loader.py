from __future__ import annotations

from pathlib import Path

from hybrid_rag.ingestion import IngestionService


def test_markdown_structure(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "guide.md"
    path.write_text(
        "# Guide\n\n"
        "Intro with **bold** and [a link](https://example.com).\n\n"
        "## Setup\n\n"
        "1. Install\n"
        "2. Run\n"
        "   - nested item\n\n"
        "```python\n"
        "print('hi')\n"
        "```\n\n"
        "| Name | Value |\n"
        "| --- | --- |\n"
        "| alpha | 42 |\n",
        encoding="utf-8",
    )
    result = service.ingest_path(path)
    assert [block.block_type for block in result.blocks] == [
        "heading",
        "paragraph",
        "heading",
        "list",
        "code",
        "table",
    ]
    assert result.blocks[1].heading_path == ["Guide"]
    assert result.blocks[2].heading_path == ["Guide", "Setup"]
    assert result.blocks[3].text == "1. Install\n2. Run\n  - nested item"
    assert result.blocks[5].text == ("| Name | Value |\n| --- | --- |\n| alpha | 42 |")


def test_markdown_blockquote_and_image(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "quote.md"
    path.write_text(
        "> Quoted text with ![diagram](image.png) alt.\n\n" "## Heading\n\nSetext?\n",
        encoding="utf-8",
    )
    result = service.ingest_path(path)
    assert result.blocks[0].block_type == "paragraph"
    assert "Quoted text with diagram alt." in result.blocks[0].text
    assert result.blocks[1].heading_path == ["Heading"]


def test_empty_markdown(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "empty.md"
    path.write_text("\n", encoding="utf-8")
    result = service.ingest_path(path)
    assert result.blocks == []
    assert result.document.page_count == 1
