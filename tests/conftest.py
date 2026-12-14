from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
import pytest

from hybrid_rag.ingestion import IngestionService, IngestionSettings, InMemoryDocumentRegistry

PAGE_WIDTH = 600
PAGE_HEIGHT = 800


def _header_footer(page: fitz.Page, number: int, total: int) -> None:
    page.insert_text((72, 26), "RUNNING HEADER", fontsize=8, fontname="helv")
    page.insert_text(
        (PAGE_WIDTH - 105, PAGE_HEIGHT - 22),
        f"Page {number} of {total}",
        fontsize=8,
        fontname="helv",
    )


def build_structured_pdf(path: Path) -> Path:
    doc = fitz.open()

    # Page 1: title, section heading and a paragraph that continues overleaf.
    page = doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    _header_footer(page, 1, 3)
    page.insert_text((72, 90), "Hybrid Retrieval Systems", fontsize=24, fontname="hebo")
    page.insert_text((72, 122), "Introduction", fontsize=16, fontname="hebo")
    page.insert_textbox(
        fitz.Rect(72, 155, 525, 260),
        "Retrieval augmented generation combines semantic search with language "
        "models. Dense retrieval captures paraphrase, while sparse retrieval "
        "preserves exact identifiers. This paragraph continues",
        fontsize=11,
        fontname="helv",
        lineheight=1.35,
    )

    # Page 2: continuation paragraph, then a two-column layout.
    page = doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    _header_footer(page, 2, 3)
    page.insert_textbox(
        fitz.Rect(72, 75, 525, 110),
        "on the next page. The following section explains reading order.",
        fontsize=11,
        fontname="helv",
    )
    page.insert_text((72, 140), "Two Column Layout", fontsize=16, fontname="hebo")
    page.insert_text((72, 175), "Dense Retrieval", fontsize=14, fontname="hebo")
    page.insert_text((315, 175), "Sparse Retrieval", fontsize=14, fontname="hebo")

    left_paragraphs = [
        "Dense passage one explains how embeddings map questions and passages "
        "into a shared vector space for semantic matching.",
        "Dense passage two notes that approximate nearest neighbour indexes "
        "keep latency low for interactive search.",
        "Dense passage three mentions that dense search may overlook exact "
        "error codes and acronyms.",
    ]
    right_paragraphs = [
        "Sparse passage one explains that BM25 rewards term overlap and is "
        "strong for exact identifiers such as E1042.",
        "Sparse passage two notes that lexical search can miss paraphrases "
        "when the wording changes substantially.",
        "Sparse passage three describes how sparse and dense lists are fused "
        "with reciprocal rank fusion.",
    ]
    for index, text in enumerate(left_paragraphs):
        page.insert_textbox(
            fitz.Rect(72, 195 + index * 140, 290, 195 + index * 140 + 95),
            text,
            fontsize=11,
            fontname="helv",
            lineheight=1.35,
        )
    for index, text in enumerate(right_paragraphs):
        page.insert_textbox(
            fitz.Rect(315, 195 + index * 140, 525, 195 + index * 140 + 95),
            text,
            fontsize=11,
            fontname="helv",
            lineheight=1.35,
        )

    # Page 3: table plus explanatory paragraph.
    page = doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    _header_footer(page, 3, 3)
    page.insert_text((72, 90), "Evaluation", fontsize=16, fontname="hebo")
    rows = [
        ["Method", "Recall@10", "nDCG@10"],
        ["BM25", "0.712", "0.588"],
        ["Dense", "0.801", "0.642"],
        ["Hybrid + RRF", "0.887", "0.731"],
    ]
    x0, y0 = 72, 125
    widths = [190, 135, 135]
    row_height = 28
    for row_index, row in enumerate(rows):
        y = y0 + row_index * row_height
        x = x0
        for column_index, cell in enumerate(row):
            rect = fitz.Rect(x, y, x + widths[column_index], y + row_height)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_textbox(
                fitz.Rect(rect.x0 + 5, rect.y0 + 6, rect.x1 - 5, rect.y1 - 4),
                cell,
                fontsize=10,
                fontname="helv",
            )
            x += widths[column_index]
    page.insert_textbox(
        fitz.Rect(72, 285, 525, 360),
        "The table shows that hybrid retrieval with fusion improves both recall "
        "and ranking quality over either retriever alone.",
        fontsize=11,
        fontname="helv",
        lineheight=1.35,
    )

    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def settings(tmp_path: Path) -> IngestionSettings:
    return IngestionSettings(
        ocr_enabled=False,
        registry_path=tmp_path / "registry.db",
    )


@pytest.fixture
def service(settings: IngestionSettings) -> IngestionService:
    registry = InMemoryDocumentRegistry()
    with IngestionService(settings=settings, registry=registry) as instance:
        yield instance


@pytest.fixture
def structured_pdf(tmp_path: Path) -> Path:
    return build_structured_pdf(tmp_path / "structured.pdf")


@pytest.fixture
def encrypted_pdf(tmp_path: Path, structured_pdf: Path) -> Path:
    target = tmp_path / "encrypted.pdf"
    doc = fitz.open(structured_pdf)
    doc.save(
        target,
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw="user-secret",
    )
    doc.close()
    return target
