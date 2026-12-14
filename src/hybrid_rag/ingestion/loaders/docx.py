"""DOCX loader using python-docx, preserving styles and document order."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from hybrid_rag.ingestion.formats import DocumentFormat
from hybrid_rag.ingestion.loaders.base import BaseLoader
from hybrid_rag.ingestion.loaders.headings import HeadingTracker
from hybrid_rag.ingestion.models import RawBlock
from hybrid_rag.ingestion.normalization import rows_to_markdown

_HEADING_STYLE_RE = re.compile(r"^heading\s*([1-6])$", re.IGNORECASE)
_MONO_FONTS = ("courier", "consolas", "mono", "menlo", "source code", "lucida console")


def _weighted_median(values: list[tuple[float, int]]) -> float:
    """Return the median of values weighted by character count."""

    total = sum(weight for _, weight in values)
    if total <= 0:
        return 11.0
    target = total / 2
    running = 0
    for value, weight in sorted(values):
        running += weight
        if running >= target:
            return value
    return sorted(values)[-1][0]


def _body_font_size(document: DocxDocument) -> float:
    weighted: list[tuple[float, int]] = []
    for paragraph in document.paragraphs:
        for run in paragraph.runs:
            if not run.text.strip():
                continue
            size = run.font.size
            if size is not None:
                weighted.append((size.pt, len(run.text)))
    if weighted:
        return _weighted_median(weighted)

    try:
        normal_size = document.styles["Normal"].font.size
        if normal_size is not None:
            return float(normal_size.pt)
    except KeyError:
        pass
    return 11.0


def _heading_size_levels(document: DocxDocument, body_size: float) -> list[float]:
    sizes: Counter[float] = Counter()
    for paragraph in document.paragraphs:
        for run in paragraph.runs:
            size = run.font.size
            if size is not None and size.pt > body_size * 1.15:
                sizes[round(size.pt, 1)] += len(run.text)

    clusters: list[float] = []
    for heading_size, chars in sorted(sizes.items(), reverse=True):
        if chars < 3:
            continue
        if clusters and abs(clusters[-1] - heading_size) < 0.75:
            continue
        clusters.append(heading_size)
    return clusters[:6]


def _font_name(run: object, paragraph: Paragraph) -> str:
    font = getattr(run, "font", None)
    name = getattr(font, "name", None)
    if name:
        return str(name)
    style_font = getattr(paragraph.style, "font", None)
    if style_font is not None and style_font.name:
        return str(style_font.name)
    return ""


def _is_monospace(paragraph: Paragraph) -> bool:
    runs = [run for run in paragraph.runs if run.text.strip()]
    if not runs:
        return False
    mono = 0
    for run in runs:
        name = _font_name(run, paragraph).lower()
        if any(token in name for token in _MONO_FONTS):
            mono += 1
    return mono / len(runs) >= 0.6


def _is_list(paragraph: Paragraph, style_name: str) -> bool:
    if "list" in style_name:
        return True
    p_pr = paragraph._p.pPr
    return p_pr is not None and p_pr.numPr is not None


def _paragraph_heading_level(
    paragraph: Paragraph,
    style_name: str,
    body_size: float,
    size_levels: list[float],
) -> int | None:
    if style_name == "title":
        return 1
    if style_name == "subtitle":
        return 2
    match = _HEADING_STYLE_RE.match(style_name)
    if match:
        return int(match.group(1))

    sizes = [run.font.size.pt for run in paragraph.runs if run.font.size is not None]
    if not sizes:
        return None
    size = max(sizes)
    if size <= body_size * 1.15:
        return None
    if size_levels:
        nearest = min(range(len(size_levels)), key=lambda index: abs(size_levels[index] - size))
        return min(nearest + 1, 6)
    ratio = size / body_size
    if ratio >= 1.6:
        return 1
    if ratio >= 1.3:
        return 2
    return 3


def _count_page_breaks(element: Any) -> int:
    count = 0
    for br in element.findall(".//" + qn("w:br")):
        if br.get(qn("w:type")) == "page":
            count += 1
    count += len(element.findall(".//" + qn("w:lastRenderedPageBreak")))
    return count


def _render_table(table: Table) -> str:
    rows: list[list[str]] = []
    for row in table.rows:
        cells: list[str] = []
        seen: set[int] = set()
        for cell in row.cells:
            key = id(cell._tc)
            if key in seen:  # merged cell repeated across grid columns
                continue
            seen.add(key)
            cells.append(" ".join(cell.text.split()))
        if any(cells):
            rows.append(cells)
    return rows_to_markdown(rows)


class DocxLoader(BaseLoader):
    format = DocumentFormat.DOCX

    def _load(self, path: Path) -> list[RawBlock]:
        try:
            document = Document(str(path))
        except Exception as exc:
            raise ValueError(f"Unable to open DOCX document: {exc}") from exc

        body_size = _body_font_size(document)
        size_levels = _heading_size_levels(document, body_size)
        tracker = HeadingTracker()
        blocks: list[RawBlock] = []
        page = 1

        for child in document.element.body.iterchildren():
            if child.tag == qn("w:p"):
                paragraph = Paragraph(child, document)
                text = paragraph.text.strip()
                style_name = (getattr(paragraph.style, "name", "") or "").strip().lower()

                if not text:
                    page += _count_page_breaks(child)
                    continue

                heading_level = _paragraph_heading_level(
                    paragraph, style_name, body_size, size_levels
                )
                if heading_level is not None:
                    heading_path = tracker.update(heading_level, text)
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=page,
                            block_type="heading",
                            heading_path=heading_path,
                            text=text,
                        )
                    )
                elif _is_monospace(paragraph) or "code" in style_name:
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=page,
                            block_type="code",
                            heading_path=tracker.current,
                            text=text,
                        )
                    )
                elif _is_list(paragraph, style_name):
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=page,
                            block_type="list",
                            heading_path=tracker.current,
                            text=f"- {text}",
                        )
                    )
                else:
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=page,
                            block_type="paragraph",
                            heading_path=tracker.current,
                            text=text,
                        )
                    )

                page += _count_page_breaks(child)

            elif child.tag == qn("w:tbl"):
                table = Table(child, document)
                text = _render_table(table)
                if text:
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=page,
                            block_type="table",
                            heading_path=tracker.current,
                            text=text,
                        )
                    )
                page += _count_page_breaks(child)

        self._page_count = page if blocks else 0
        if not blocks:
            self.warn("Document contains no extractable text.")
        return blocks
