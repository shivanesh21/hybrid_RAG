"""Citation header, filename and snippet formatting helpers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from urllib.parse import unquote, urlsplit

_PATH_SPLIT_RE = re.compile(r"[\\/]")


def source_filename(source: str | None, *, fallback_title: str = "", fallback_id: str = "") -> str:
    """Return a display filename from a path or URL."""

    raw = (source or "").strip()
    if raw:
        path = urlsplit(raw).path if "://" in raw else raw
        name = _PATH_SPLIT_RE.split(path.rstrip("/\\"))[-1]
        name = unquote(name)
        if name:
            return name
    title = fallback_title.strip()
    if title:
        return title
    return fallback_id or "unknown"


def heading_text(heading_path: Sequence[str]) -> str:
    """Join heading breadcrumbs with ``" > "``."""

    return " > ".join(part.strip() for part in heading_path if part.strip())


def format_citation_header(
    tag: str,
    *,
    filename: str,
    page: int | None,
    heading: str,
) -> str:
    """Format ``[1] (Source: report.pdf, p.12, “2.3 Indexing”)``."""

    parts = [f"Source: {filename}"]
    if page is not None:
        parts.append(f"p.{page}")
    if heading:
        parts.append(f"\u201c{heading}\u201d")
    return f"{tag} ({', '.join(parts)})"


def render_passage(
    *,
    tag: str,
    filename: str,
    page: int | None,
    heading: str,
    text: str,
) -> str:
    """Render one cited passage as header plus chunk text."""

    header = format_citation_header(
        tag,
        filename=filename,
        page=page,
        heading=heading,
    )
    return f"{header}\n{text}"


def make_snippet(text: str, max_chars: int = 160) -> str:
    """Create a short single-line UI snippet, ending with an ellipsis if cut."""

    collapsed = " ".join(text.split())
    if max_chars <= 0 or len(collapsed) <= max_chars:
        return collapsed
    clipped = collapsed[:max_chars]
    if " " in clipped:
        word_boundary = clipped.rsplit(" ", 1)[0].rstrip()
        if word_boundary:
            clipped = word_boundary
    return clipped.rstrip(" ,.;:-") + "\u2026"
