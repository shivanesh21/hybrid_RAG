"""Plain-text loader with light structure recovery."""

from __future__ import annotations

import codecs
import re
from pathlib import Path

from hybrid_rag.ingestion.formats import DocumentFormat
from hybrid_rag.ingestion.loaders.base import BaseLoader
from hybrid_rag.ingestion.loaders.headings import HeadingTracker
from hybrid_rag.ingestion.models import RawBlock
from hybrid_rag.ingestion.normalization import join_lines

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_SETEXT_RE = re.compile(r"^\s*(=+|-{2,})\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_LIST_ITEM_RE = re.compile(
    r"^\s*(?:[\u2022\u2023\u25e6\u2043\u2219\u00b7\u25aa\u25ab]|[-*+]|\d{1,3}[.)]|[a-zA-Z][.)])\s+\S"
)


def read_text_file(path: Path) -> tuple[str, str]:
    """Decode a text file, trying common encodings in a deterministic order."""

    raw = path.read_bytes()
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16"), "utf-16"
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    # latin-1 always succeeds, but keep a clear fallback for type checkers.
    return raw.decode("latin-1", errors="replace"), "latin-1"


class TextLoader(BaseLoader):
    format = DocumentFormat.TEXT

    def _load(self, path: Path) -> list[RawBlock]:
        text, encoding = read_text_file(path)
        if encoding not in {"utf-8", "utf-8-sig"}:
            self.warn(f"Decoded text using fallback encoding {encoding!r}.")
        if not text.strip():
            self.warn("Document contains no extractable text.")
            self._page_count = 1
            return []

        blocks: list[RawBlock] = []
        tracker = HeadingTracker()
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        paragraph: list[str] = []

        def flush_paragraph() -> None:
            if not paragraph:
                return
            content = join_lines([line.strip() for line in paragraph])
            paragraph.clear()
            if not content:
                return
            blocks.append(
                RawBlock(
                    doc_id=self.doc_id,
                    page=1,
                    block_type="list" if _is_list_block(content) else "paragraph",
                    heading_path=tracker.current,
                    text=content,
                )
            )

        index = 0
        while index < len(lines):
            line = lines[index]
            stripped = line.strip()

            if not stripped:
                flush_paragraph()
                index += 1
                continue

            fence = _FENCE_RE.match(line)
            if fence:
                flush_paragraph()
                marker = fence.group(1)
                index += 1
                code: list[str] = []
                while index < len(lines) and not lines[index].strip().startswith(marker):
                    code.append(lines[index])
                    index += 1
                index += 1  # closing fence, if present
                blocks.append(
                    RawBlock(
                        doc_id=self.doc_id,
                        page=1,
                        block_type="code",
                        heading_path=tracker.current,
                        text="\n".join(code),
                    )
                )
                continue

            atx = _ATX_HEADING_RE.match(stripped)
            if atx:
                flush_paragraph()
                heading_path = tracker.update(len(atx.group(1)), atx.group(2).strip())
                blocks.append(
                    RawBlock(
                        doc_id=self.doc_id,
                        page=1,
                        block_type="heading",
                        heading_path=heading_path,
                        text=atx.group(2).strip(),
                    )
                )
                index += 1
                continue

            if index + 1 < len(lines) and _SETEXT_RE.match(lines[index + 1]) and stripped:
                flush_paragraph()
                level = 1 if lines[index + 1].strip().startswith("=") else 2
                heading_path = tracker.update(level, stripped)
                blocks.append(
                    RawBlock(
                        doc_id=self.doc_id,
                        page=1,
                        block_type="heading",
                        heading_path=heading_path,
                        text=stripped,
                    )
                )
                index += 2
                continue

            if _LIST_ITEM_RE.match(line):
                flush_paragraph()
                list_lines: list[str] = []
                while index < len(lines):
                    candidate = lines[index]
                    if not candidate.strip():
                        break
                    if _ATX_HEADING_RE.match(candidate.strip()) or _FENCE_RE.match(candidate):
                        break
                    if _LIST_ITEM_RE.match(candidate) or candidate.startswith(("  ", "\t")):
                        list_lines.append(candidate.rstrip())
                        index += 1
                        continue
                    break
                if list_lines:
                    blocks.append(
                        RawBlock(
                            doc_id=self.doc_id,
                            page=1,
                            block_type="list",
                            heading_path=tracker.current,
                            text="\n".join(list_lines),
                        )
                    )
                continue

            paragraph.append(line)
            index += 1

        flush_paragraph()
        self._page_count = 1
        if not blocks:
            self.warn("Document contains no extractable text.")
        return blocks


def _is_list_block(text: str) -> bool:
    lines = [line for line in text.split("\n") if line.strip()]
    return bool(lines) and all(_LIST_ITEM_RE.match(line) for line in lines)
