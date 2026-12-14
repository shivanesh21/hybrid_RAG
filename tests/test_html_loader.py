from __future__ import annotations

from pathlib import Path

from hybrid_rag.ingestion import IngestionService


def test_html_semantic_blocks(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "page.html"
    path.write_text(
        "<html><head><title>x</title><script>bad()</script><style>.x{}</style></head>"
        "<body>"
        "<h1>Title</h1>"
        "<p>Hello <b>world</b>.</p>"
        "<ul><li>One</li><li>Two<ul><li>Nested</li></ul></li></ul>"
        "<table><thead><tr><th>A</th><th>B</th></tr></thead>"
        "<tbody><tr><td>1</td><td>2</td></tr></tbody></table>"
        "<pre>code here\n    indented</pre>"
        "</body></html>",
        encoding="utf-8",
    )
    result = service.ingest_path(path)
    assert [block.block_type for block in result.blocks] == [
        "heading",
        "paragraph",
        "list",
        "table",
        "code",
    ]
    assert result.blocks[1].text == "Hello world."
    assert result.blocks[2].text == "- One\n- Two\n  - Nested"
    assert result.blocks[3].text == "| A | B |\n| --- | --- |\n| 1 | 2 |"
    assert "bad()" not in " ".join(block.text for block in result.blocks)
    assert result.blocks[4].text == "code here\n    indented"


def test_html_entities_and_nested_sections(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "entity.html"
    path.write_text(
        "<html><body><main><section><h2>A &amp; B</h2>"
        "<div><p>Caf&eacute; &lt;test&gt;.</p></div></section></main></body></html>",
        encoding="utf-8",
    )
    result = service.ingest_path(path)
    assert result.blocks[0].heading_path == ["A & B"]
    assert result.blocks[1].text == "Café <test>."


def test_html_without_semantic_tags_uses_text_fallback(
    service: IngestionService, tmp_path: Path
) -> None:
    path = tmp_path / "bare.html"
    path.write_text("<html><body>Just text</body></html>", encoding="utf-8")
    result = service.ingest_path(path)
    assert len(result.blocks) == 1
    assert result.blocks[0].text == "Just text"


def test_html_text_in_div_without_paragraph_is_kept(
    service: IngestionService, tmp_path: Path
) -> None:
    path = tmp_path / "divs.html"
    path.write_text(
        "<html><body><h1>Title</h1><div>Loose text</div><p>Paragraph</p></body></html>",
        encoding="utf-8",
    )
    result = service.ingest_path(path)
    assert [block.text for block in result.blocks] == ["Title", "Loose text", "Paragraph"]
