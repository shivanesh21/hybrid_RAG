"""Splitters for atomic structures (Markdown tables and code blocks)."""

from __future__ import annotations

import re

from hybrid_rag.chunking.tokenization import count_tokens, split_text_by_tokens

_SEPARATOR_CELL_RE = re.compile(r"^\s*:?-{2,}:?\s*$")


def split_markdown_table(text: str, max_tokens: int) -> list[str]:
    """Split a Markdown table by rows, repeating the header in every piece."""

    stripped = text.strip("\n")
    if not stripped.strip():
        return []
    lines = [line for line in stripped.splitlines() if line.strip()]
    if not lines:
        return []

    header: list[str] = []
    body: list[str]
    if len(lines) >= 2 and _is_separator(lines[1]):
        header = lines[:2]
        body = lines[2:]
    else:
        body = lines

    if not body:
        return ["\n".join(header)] if header else []
    if count_tokens(stripped) <= max_tokens:
        return [stripped]

    pieces: list[str] = []
    current = list(header)
    has_body = False
    for row in body:
        candidate = "\n".join([*current, row])
        if has_body and count_tokens(candidate) > max_tokens:
            pieces.append("\n".join(current))
            current = list(header)
            has_body = False
        current.append(row)
        has_body = True

    if has_body:
        pieces.append("\n".join(current))
    return pieces


def split_code(text: str, max_tokens: int) -> list[str]:
    """Split a code block by lines, never cutting a line unless it is oversized."""

    stripped = text.strip("\n")
    if not stripped.strip():
        return []
    lines = stripped.splitlines()
    if count_tokens(stripped) <= max_tokens:
        return [stripped]

    pieces: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for line in lines:
        line_tokens = count_tokens(line)
        if line_tokens > max_tokens:
            if current:
                pieces.append("\n".join(current))
                current = []
                current_tokens = 0
            pieces.extend(split_text_by_tokens(line, max_tokens))
            continue
        if current and current_tokens + line_tokens > max_tokens:
            pieces.append("\n".join(current))
            current = []
            current_tokens = 0
        current.append(line)
        current_tokens += line_tokens

    if current:
        pieces.append("\n".join(current))
    return [piece for piece in pieces if piece.strip()]


def _is_separator(line: str) -> bool:
    cells = [cell for cell in line.strip().strip("|").split("|")]
    return bool(cells) and all(_SEPARATOR_CELL_RE.match(cell) for cell in cells)
