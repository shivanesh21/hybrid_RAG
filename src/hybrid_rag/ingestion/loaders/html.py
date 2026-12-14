"""Semantic HTML loader built on BeautifulSoup."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from bs4 import BeautifulSoup, Tag
from bs4.element import NavigableString

from hybrid_rag.ingestion.formats import DocumentFormat
from hybrid_rag.ingestion.loaders.base import BaseLoader
from hybrid_rag.ingestion.loaders.headings import HeadingTracker
from hybrid_rag.ingestion.models import RawBlock
from hybrid_rag.ingestion.normalization import rows_to_markdown

_SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "canvas"}
_HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_CLOSING_PUNCT_SPACE_RE = re.compile(r"\s+([,.;:!?%\]\)])")
_OPENING_PUNCT_SPACE_RE = re.compile(r"([\[(])\s+")


def _clean_inline_text(text: str) -> str:
    text = " ".join(text.split())
    text = _CLOSING_PUNCT_SPACE_RE.sub(r"\1", text)
    return _OPENING_PUNCT_SPACE_RE.sub(r"\1", text)


_BLOCK_TAGS = set(_HEADING_TAGS) | {
    "p",
    "pre",
    "table",
    "ul",
    "ol",
    "figcaption",
}


def _iter_content(root: Tag) -> Iterator[Tag]:
    """Yield semantic blocks in document order without visiting descendants twice."""

    for child in root.children:
        if not isinstance(child, Tag):
            continue
        name = child.name.lower()
        if name in _SKIP_TAGS:
            continue
        if name in _BLOCK_TAGS:
            yield child
            continue
        # Text living directly in a div/section (without a <p>) is common.
        # Treat the outermost such container as one paragraph, while still
        # descending when real block elements are present.
        if child.find(list(_BLOCK_TAGS)) is None:
            yield child
            continue
        yield from _iter_content(child)


def _text_without_nested_lists(element: Tag) -> str:
    pieces: list[str] = []

    def visit(node: Tag) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                pieces.append(str(child))
            elif isinstance(child, Tag):
                if child.name.lower() in {"ul", "ol"}:
                    continue
                visit(child)
                pieces.append(" ")

    visit(element)
    return _clean_inline_text("".join(pieces))


def _render_list(element: Tag, depth: int = 0) -> list[str]:
    ordered = element.name.lower() == "ol"
    lines: list[str] = []
    number = 1
    for child in element.find_all("li", recursive=False):
        text = _text_without_nested_lists(child)
        marker = f"{number}." if ordered else "-"
        if text:
            lines.append(f"{'  ' * depth}{marker} {text}")
        number += 1
        for nested in child.find_all(["ul", "ol"], recursive=False):
            lines.extend(_render_list(nested, depth + 1))
    return lines


def _render_table(element: Tag) -> str:
    rows: list[list[str]] = []
    for tr in element.find_all("tr"):
        cells: list[str] = []
        for cell in tr.find_all(["th", "td"], recursive=False):
            cells.append(_clean_inline_text(cell.get_text(" ", strip=True)))
        if cells:
            rows.append(cells)
    return rows_to_markdown(rows)


class HTMLLoader(BaseLoader):
    format = DocumentFormat.HTML

    def _load(self, path: Path) -> list[RawBlock]:
        raw = path.read_bytes()
        soup = BeautifulSoup(raw, "html.parser")
        for element in soup.find_all(list(_SKIP_TAGS)):
            element.decompose()

        root = soup.body or soup
        blocks: list[RawBlock] = []
        tracker = HeadingTracker()

        for element in _iter_content(root):
            name = element.name.lower()

            if name in _HEADING_TAGS:
                text = _clean_inline_text(element.get_text(" ", strip=True))
                if not text:
                    continue
                level = _HEADING_TAGS[name]
                heading_path = tracker.update(level, text)
                blocks.append(
                    RawBlock(
                        doc_id=self.doc_id,
                        page=1,
                        block_type="heading",
                        heading_path=heading_path,
                        text=text,
                    )
                )
                continue

            if name == "pre":
                text = element.get_text()
                if text.strip():
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=1,
                            block_type="code",
                            heading_path=tracker.current,
                            text=text,
                        )
                    )
                continue

            if name == "table":
                text = _render_table(element)
                if text:
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=1,
                            block_type="table",
                            heading_path=tracker.current,
                            text=text,
                        )
                    )
                continue

            if name in {"ul", "ol"}:
                text = "\n".join(_render_list(element))
                if text:
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=1,
                            block_type="list",
                            heading_path=tracker.current,
                            text=text,
                        )
                    )
                continue

            text = _clean_inline_text(element.get_text(" ", strip=True))
            if text:
                blocks.append(
                    RawBlock(
                        doc_id=self.doc_id,
                        page=1,
                        block_type="paragraph",
                        heading_path=tracker.current,
                        text=text,
                    )
                )

        if not blocks:
            fallback = _clean_inline_text(root.get_text(" ", strip=True))
            if fallback:
                blocks.append(
                    RawBlock(
                        doc_id=self.doc_id,
                        page=1,
                        block_type="paragraph",
                        heading_path=[],
                        text=fallback,
                    )
                )

        self._page_count = 1
        if not blocks:
            self.warn("Document contains no extractable text.")
        return blocks
