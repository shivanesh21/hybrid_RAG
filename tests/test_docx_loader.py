from __future__ import annotations

from pathlib import Path

from docx import Document

from hybrid_rag.ingestion import IngestionService


def test_docx_styles_and_document_order(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "report.docx"
    doc = Document()
    doc.add_heading("Report", level=1)
    doc.add_paragraph("First paragraph.")
    doc.add_heading("Methods", level=2)
    doc.add_paragraph("Second paragraph.")
    doc.add_paragraph("Bullet item", style="List Bullet")

    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "alpha"
    table.cell(1, 1).text = "42"
    doc.save(path)

    result = service.ingest_path(path)
    assert [block.block_type for block in result.blocks] == [
        "heading",
        "paragraph",
        "heading",
        "paragraph",
        "list",
        "table",
    ]
    assert result.blocks[2].heading_path == ["Report", "Methods"]
    assert result.blocks[4].text == "- Bullet item"
    assert result.blocks[5].text == ("| Name | Value |\n| --- | --- |\n| alpha | 42 |")


def test_docx_page_breaks_advance_page_numbers(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "pages.docx"
    doc = Document()
    doc.add_paragraph("Page one")
    doc.add_page_break()
    doc.add_paragraph("Page two")
    doc.add_page_break()
    doc.add_paragraph("Page three")
    doc.save(path)

    result = service.ingest_path(path)
    assert [block.page for block in result.blocks] == [1, 2, 3]
    assert result.document.page_count == 3


def test_empty_docx(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "empty.docx"
    Document().save(path)
    result = service.ingest_path(path)
    assert result.blocks == []
    assert result.document.page_count == 0
    assert any("no extractable text" in warning for warning in result.warnings)
