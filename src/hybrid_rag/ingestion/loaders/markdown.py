"""Markdown loader built on markdown-it-py tokens."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token

from hybrid_rag.ingestion.formats import DocumentFormat
from hybrid_rag.ingestion.loaders.base import BaseLoader
from hybrid_rag.ingestion.loaders.headings import HeadingTracker
from hybrid_rag.ingestion.models import RawBlock
from hybrid_rag.ingestion.normalization import rows_to_markdown

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _inline_text(token: Token) -> str:
    """Flatten inline tokens while keeping readable text and breaks."""

    if not token.children:
        return _HTML_TAG_RE.sub("", token.content)

    pieces: list[str] = []
    for child in token.children:
        if child.type in {"text", "code_inline"}:
            pieces.append(child.content)
        elif child.type in {"softbreak", "hardbreak"}:
            pieces.append(" ")
        elif child.type == "image":
            alt = _inline_text(child) if child.children else child.content
            pieces.append(alt)
        elif child.type == "html_inline":
            pieces.append(_HTML_TAG_RE.sub("", child.content))
        elif child.type in {"emoji", "footnote_ref"}:
            pieces.append(child.content)
    return "".join(pieces).strip()


def _consume_list(tokens: list[Token], start: int) -> tuple[str, int]:
    """Render a Markdown list into indented plain-text list items."""

    list_stack: list[dict[str, Any]] = []
    lines: list[str] = []
    index = start

    while index < len(tokens):
        token = tokens[index]

        if token.type in {"bullet_list_open", "ordered_list_open"}:
            start_number = 1
            if token.type == "ordered_list_open":
                raw_start = token.attrGet("start")
                if raw_start is not None:
                    try:
                        start_number = int(raw_start)
                    except ValueError:
                        start_number = 1
            list_stack.append(
                {
                    "type": "ol" if token.type == "ordered_list_open" else "ul",
                    "next": start_number,
                }
            )
        elif token.type == "list_item_open":
            if list_stack:
                current = list_stack[-1]
                marker = "-" if current["type"] == "ul" else f"{current['next']}."
                current["next"] += 1
                indent = "  " * (len(list_stack) - 1)
                lines.append(f"{indent}{marker} ")
        elif token.type == "inline" and lines:
            text = _inline_text(token)
            if text:
                if lines[-1].rstrip().endswith(("-", ".", ")")) and lines[-1].endswith(" "):
                    lines[-1] += text
                else:
                    lines[-1] += text
        elif token.type in {"bullet_list_close", "ordered_list_close"}:
            if list_stack:
                list_stack.pop()
            if not list_stack:
                index += 1
                break

        index += 1

    return "\n".join(line.rstrip() for line in lines if line.strip()), index


def _consume_table(tokens: list[Token], start: int) -> tuple[str, int]:
    rows: list[list[str]] = []
    index = start
    in_cell = False

    while index < len(tokens):
        token = tokens[index]
        if token.type == "table_close":
            index += 1
            break
        if token.type == "tr_open":
            rows.append([])
        elif token.type in {"th_open", "td_open"}:
            in_cell = True
            if not rows:
                rows.append([])
            rows[-1].append("")
        elif token.type == "inline" and in_cell and rows:
            rows[-1][-1] = _inline_text(token)
        elif token.type in {"th_close", "td_close"}:
            in_cell = False
        index += 1

    return rows_to_markdown(rows), index


class MarkdownLoader(BaseLoader):
    format = DocumentFormat.MARKDOWN

    def _load(self, path: Path) -> list[RawBlock]:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        if not text.strip():
            self.warn("Document contains no extractable text.")
            self._page_count = 1
            return []

        parser = MarkdownIt("commonmark", {"html": False}).enable("table")
        tokens = parser.parse(text)

        blocks: list[RawBlock] = []
        tracker = HeadingTracker()
        index = 0

        while index < len(tokens):
            token = tokens[index]

            if token.type == "heading_open" and index + 1 < len(tokens):
                level = int(token.tag[1])
                inline = tokens[index + 1]
                title = _inline_text(inline)
                if title:
                    heading_path = tracker.update(level, title)
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=1,
                            block_type="heading",
                            heading_path=heading_path,
                            text=title,
                        )
                    )
                index += 3
                continue

            if token.type == "paragraph_open" and index + 1 < len(tokens):
                content = _inline_text(tokens[index + 1])
                if content:
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=1,
                            block_type="paragraph",
                            heading_path=tracker.current,
                            text=content,
                        )
                    )
                index += 3
                continue

            if token.type in {"bullet_list_open", "ordered_list_open"}:
                content, index = _consume_list(tokens, index)
                if content:
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=1,
                            block_type="list",
                            heading_path=tracker.current,
                            text=content,
                        )
                    )
                continue

            if token.type == "table_open":
                content, index = _consume_table(tokens, index)
                if content:
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=1,
                            block_type="table",
                            heading_path=tracker.current,
                            text=content,
                        )
                    )
                continue

            if token.type in {"fence", "code_block"}:
                if token.content.strip():
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=1,
                            block_type="code",
                            heading_path=tracker.current,
                            text=token.content,
                        )
                    )
                index += 1
                continue

            if token.type == "html_block":
                content = _HTML_TAG_RE.sub(" ", token.content)
                content = re.sub(r"\s+", " ", content).strip()
                if content:
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=1,
                            block_type="paragraph",
                            heading_path=tracker.current,
                            text=content,
                        )
                    )

            index += 1

        self._page_count = 1
        if not blocks:
            self.warn("Document contains no extractable text.")
        return blocks
