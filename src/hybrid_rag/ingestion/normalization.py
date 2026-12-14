"""Text cleanup and paragraph-joining utilities.

Normalization is deliberately conservative: it removes presentation artefacts
(control characters, soft hyphens, PDF line breaks) while preserving the
content needed for retrieval and citations.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from hybrid_rag.ingestion.models import BlockType

_LINEBREAK_HYPHEN_RE = re.compile(r"(?<=[A-Za-z])[-\u2010\u2011]\s*\n\s*(?=[a-z])")
_SPACES_RE = re.compile(r"[ \t\f\v]+")
_TRAILING_SPACES_RE = re.compile(r"[ \t]+$", re.MULTILINE)
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
_PAGE_NUMBER_RE = re.compile(
    r"""(?ix)
    ^[\s\-\u2013\u2014_.\u00b7]*
    (?:
        (?:page|p\.)\s*)?
        (?:\d{1,5}|[ivxlcdm]{1,7})
        (?:\s*(?:of|/)\s*(?:\d{1,5}|[ivxlcdm]{1,7}))?
    [\s\-\u2013\u2014_.\u00b7]*$
    """
)
_DIGITS_RE = re.compile(r"\d+")


def _base_cleanup(text: str) -> str:
    """Unicode-normalize and strip non-printing characters, keeping newlines."""

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\ufeff", "").replace("\u00ad", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned: list[str] = []
    for char in text:
        if char in "\n\t":
            cleaned.append(char)
            continue
        category = unicodedata.category(char)
        if category in {"Cc", "Cf", "Cs", "Co", "Cn"}:
            continue
        cleaned.append(char)
    return "".join(cleaned)


def normalize_text(text: str) -> str:
    """Normalize a heading or paragraph into a single cleaned line."""

    text = _base_cleanup(text)
    text = _LINEBREAK_HYPHEN_RE.sub("", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = _SPACES_RE.sub(" ", text)
    return text.strip()


def normalize_multiline(text: str) -> str:
    """Normalize list/table text while retaining meaningful line breaks."""

    text = _base_cleanup(text)
    lines = [_SPACES_RE.sub(" ", line).strip() for line in text.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    text = "\n".join(lines)
    return _MULTI_BLANK_LINES_RE.sub("\n\n", text).strip()


def normalize_list(text: str) -> str:
    """Normalize list text while preserving nesting indentation."""

    text = _base_cleanup(text)
    lines: list[str] = []
    for raw_line in text.split("\n"):
        leading = raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]
        content = _SPACES_RE.sub(" ", raw_line.strip())
        if content:
            lines.append(f"{leading}{content}")
    return "\n".join(lines).strip()


def normalize_code(text: str) -> str:
    """Normalize code without collapsing indentation or internal spacing."""

    text = _base_cleanup(text)
    lines = [line.rstrip(" \t") for line in text.split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def normalize_block_text(block_type: BlockType, text: str) -> str:
    if block_type in {"heading", "paragraph"}:
        return normalize_text(text)
    if block_type == "code":
        return normalize_code(text)
    if block_type == "list":
        return normalize_list(text)
    return normalize_multiline(text)


def _join_two(left: str, right: str) -> str:
    left = left.rstrip()
    right = right.lstrip()
    if not left:
        return right
    if not right:
        return left
    if left.endswith(("-", "\u2010", "\u2011")) and right[:1].islower():
        return left[:-1] + right
    return f"{left} {right}"


def join_lines(lines: list[str]) -> str:
    """Join PDF text lines into a paragraph, repairing hyphenated words."""

    result = ""
    for line in lines:
        result = _join_two(result, line)
    return result


def merge_continuation(left: str, right: str) -> str:
    """Join a paragraph that continues at the top of the next page."""

    return _join_two(left, right)


def ends_sentence(text: str) -> bool:
    stripped = text.rstrip()
    if not stripped:
        return True
    # Allow closing quotes/brackets after terminal punctuation.
    stripped = re.sub(r"[\"'\u201d\u2019)\]\}]+$", "", stripped)
    return stripped.endswith((".", "!", "?", "\u2026", "\u3002", "\uff01", "\uff1f", ":", ";"))


def starts_continuation(text: str) -> bool:
    """Heuristic for whether a new page starts mid-paragraph."""

    stripped = text.lstrip()
    if not stripped:
        return False
    first = stripped[0]
    return first.islower() or first in ",;)]}"


def line_signature(text: str) -> str:
    """Stable signature for repeated header/footer detection.

    Numbers are replaced so ``Page 3 of 10`` and ``Page 4 of 10`` collapse to
    the same signature.
    """

    normalized = normalize_text(text).casefold()
    return _DIGITS_RE.sub("#", normalized)


def looks_like_page_number(text: str) -> bool:
    return bool(_PAGE_NUMBER_RE.match(normalize_text(text)))


def clean_markdown_cell(value: str) -> str:
    value = normalize_text(value)
    return value.replace("|", r"\|")


def rows_to_markdown(rows: Sequence[Sequence[str | None]]) -> str:
    """Convert a table matrix to a GitHub-flavoured Markdown table."""

    cleaned: list[list[str]] = []
    for row in rows:
        cells = [clean_markdown_cell(cell or "") for cell in row]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return ""

    width = max(len(row) for row in cleaned)
    for row in cleaned:
        row.extend([""] * (width - len(row)))

    # Drop columns that are empty on every row.
    keep = [index for index in range(width) if any(row[index] for row in cleaned)]
    if not keep:
        return ""
    cleaned = [[row[index] for index in keep] for row in cleaned]

    header = cleaned[0]
    body = cleaned[1:]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(lines)
