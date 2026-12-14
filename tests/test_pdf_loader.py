from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
import pytest

from hybrid_rag.ingestion import (
    EncryptedDocumentError,
    IngestionResult,
    IngestionService,
    IngestionSettings,
    InMemoryDocumentRegistry,
)


def _text(result: IngestionResult) -> str:
    return "\n".join(block.text for block in result.blocks)


def test_pdf_headings_and_page_provenance(service: IngestionService, structured_pdf: Path) -> None:
    result = service.ingest_path(structured_pdf)
    assert result.status == "indexed"
    assert result.document.page_count == 3
    assert result.document.mime_type == "application/pdf"

    headings = [block for block in result.blocks if block.block_type == "heading"]
    assert headings[0].text == "Hybrid Retrieval Systems"
    assert headings[0].page == 1
    assert headings[1].text == "Introduction"
    assert headings[1].heading_path == [
        "Hybrid Retrieval Systems",
        "Introduction",
    ]
    assert all(block.bbox is not None for block in result.blocks)


def test_pdf_running_header_footer_and_page_numbers_removed(
    service: IngestionService, structured_pdf: Path
) -> None:
    result = service.ingest_path(structured_pdf)
    text = _text(result)
    assert "RUNNING HEADER" not in text
    assert "Page 1 of 3" not in text
    assert "Page 2 of 3" not in text
    assert "Page 3 of 3" not in text


def test_pdf_cross_page_paragraph_is_merged(
    service: IngestionService, structured_pdf: Path
) -> None:
    result = service.ingest_path(structured_pdf)
    merged = [block for block in result.blocks if "continues on the next page" in block.text]
    assert len(merged) == 1
    assert merged[0].page == 1
    assert merged[0].heading_path == [
        "Hybrid Retrieval Systems",
        "Introduction",
    ]
    # The continuation itself should no longer exist as a separate block.
    assert not any(block.text.startswith("on the next page.") for block in result.blocks)


def test_pdf_two_column_reading_order_and_heading_paths(
    service: IngestionService, structured_pdf: Path
) -> None:
    result = service.ingest_path(structured_pdf)
    page_two = [block for block in result.blocks if block.page == 2]
    texts = [block.text for block in page_two]

    dense = next(index for index, text in enumerate(texts) if text.startswith("Dense passage one"))
    sparse = next(
        index for index, text in enumerate(texts) if text.startswith("Sparse passage one")
    )
    assert dense < sparse, "left column must be read before the right column"

    dense_block = page_two[dense]
    sparse_block = page_two[sparse]
    assert dense_block.heading_path[-1] == "Dense Retrieval"
    assert sparse_block.heading_path[-1] == "Sparse Retrieval"
    assert "Two Column Layout" in dense_block.heading_path
    assert "Two Column Layout" in sparse_block.heading_path


def test_pdf_table_is_converted_to_markdown(
    service: IngestionService, structured_pdf: Path
) -> None:
    result = service.ingest_path(structured_pdf)
    tables = [block for block in result.blocks if block.block_type == "table"]
    assert len(tables) == 1
    table = tables[0]
    assert table.page == 3
    assert table.text.startswith("| Method | Recall@10 | nDCG@10 |")
    assert "| Hybrid + RRF | 0.887 | 0.731 |" in table.text
    assert table.heading_path[-1] == "Evaluation"


def test_pdf_lists_and_code_blocks(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "lists.pdf"
    doc = fitz.open()
    page = doc.new_page(width=500, height=600)
    page.insert_textbox(
        fitz.Rect(50, 60, 450, 140),
        "- First item\n- Second item",
        fontsize=11,
        fontname="helv",
        lineheight=1.4,
    )
    page.insert_textbox(
        fitz.Rect(50, 180, 450, 280),
        "def hello():\n    return 1",
        fontsize=10,
        fontname="cour",
        lineheight=1.3,
    )
    doc.save(path)
    doc.close()

    result = service.ingest_path(path)
    assert any(block.block_type == "list" and "First item" in block.text for block in result.blocks)
    assert any(block.block_type == "code" and "return 1" in block.text for block in result.blocks)


def test_encrypted_pdf_is_rejected(service: IngestionService, encrypted_pdf: Path) -> None:
    with pytest.raises(EncryptedDocumentError, match="Encrypted"):
        service.ingest_path(encrypted_pdf)


def test_empty_pdf(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "empty.pdf"
    doc = fitz.open()
    doc.new_page(width=500, height=600)
    doc.save(path)
    doc.close()

    result = service.ingest_path(path)
    assert result.blocks == []
    assert result.document.page_count == 1
    assert any("no extractable text" in warning for warning in result.warnings)


def test_ocr_fallback(
    settings: IngestionSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "scanned.pdf"
    doc = fitz.open()
    page = doc.new_page(width=500, height=600)
    page.draw_rect(fitz.Rect(40, 40, 460, 560), fill=(0.9, 0.9, 0.9))
    doc.save(path)
    doc.close()

    def fake_ocr(image: object, *args: object, **kwargs: object) -> str:
        return "Scanned invoice\nTotal: 42"

    monkeypatch.setattr(
        "hybrid_rag.ingestion.loaders.pdf.pytesseract.image_to_string",
        fake_ocr,
    )
    ocr_settings = settings.model_copy(update={"ocr_enabled": True})
    registry = InMemoryDocumentRegistry()
    with IngestionService(settings=ocr_settings, registry=registry) as service:
        result = service.ingest_path(path)

    assert any("Scanned invoice" in block.text for block in result.blocks)
    assert any("OCR" in warning for warning in result.warnings)


def test_ocr_missing_tesseract_warns_and_continues(
    settings: IngestionSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "scanned.pdf"
    doc = fitz.open()
    doc.new_page(width=500, height=600)
    doc.save(path)
    doc.close()

    def raise_missing(*args: object, **kwargs: object) -> str:
        raise __import__("pytesseract").TesseractNotFoundError()

    monkeypatch.setattr(
        "hybrid_rag.ingestion.loaders.pdf.pytesseract.image_to_string",
        raise_missing,
    )
    ocr_settings = settings.model_copy(update={"ocr_enabled": True})
    registry = InMemoryDocumentRegistry()
    with IngestionService(settings=ocr_settings, registry=registry) as service:
        result = service.ingest_path(path)

    assert result.blocks == []
    assert any("Tesseract" in warning for warning in result.warnings)


def test_corrupt_pdf_raises_parse_error(service: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "corrupt.pdf"
    path.write_bytes(b"%PDF-1.7\nthis is not a real pdf")
    with pytest.raises(Exception, match="PDF"):
        service.ingest_path(path)
