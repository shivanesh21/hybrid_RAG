"""Filter extraction and merging for Module 4 query processing.

Explicit filter tokens such as ``tag:retrieval``, ``doc:manual.pdf``,
``after:2023-01-01`` and ``before:2024-01-01`` are parsed and removed from the
retrieval text.  Natural constraints such as "in the 2023 report" are
optionally inferred as payload filters.  Structured UI filters are accepted
through :func:`parse_filters` and merged with extracted filters.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from hybrid_rag.query.models import QueryFilters

_VALUE_PATTERN = r"""(?:"([^"]+)"|'([^']+)'|“([^”]+)”|([^\s,;]+(?:\s*,\s*[^\s,;]+)*))"""

_TAG_RE = re.compile(r"\btags?\s*:\s*" + _VALUE_PATTERN, re.IGNORECASE)
_DOC_ID_RE = re.compile(r"\bdoc_id\s*:\s*" + _VALUE_PATTERN, re.IGNORECASE)
_DOCUMENT_RE = re.compile(r"\b(?:document|doc|title)\s*:\s*" + _VALUE_PATTERN, re.IGNORECASE)
_AFTER_DIRECTIVE_RE = re.compile(
    r"\b(?:after|from|since)\s*:\s*(\d{4}-\d{2}-\d{2}|\d{4}-\d{2}|\d{4})\b",
    re.IGNORECASE,
)
_BEFORE_DIRECTIVE_RE = re.compile(
    r"\b(?:before|until|to)\s*:\s*(\d{4}-\d{2}-\d{2}|\d{4}-\d{2}|\d{4})\b",
    re.IGNORECASE,
)

_YEAR = r"(?:19|20)\d{2}"
_BETWEEN_RE = re.compile(rf"\bbetween\s+({_YEAR})\s+and\s+({_YEAR})\b", re.IGNORECASE)
_FROM_TO_RE = re.compile(
    rf"\bfrom\s+({_YEAR})\s+(?:to|through|until)\s+({_YEAR})\b",
    re.IGNORECASE,
)
_RANGE_DASH_RE = re.compile(
    rf"\b({_YEAR})\s*(?:-|\u2013|\u2014|to)\s*({_YEAR})\b",
    re.IGNORECASE,
)
_SINCE_RE = re.compile(rf"\b(?:since|after)\s+({_YEAR})\b", re.IGNORECASE)
_BEFORE_NATURAL_RE = re.compile(
    rf"\b(?:before|until|prior\s+to)\s+({_YEAR})\b",
    re.IGNORECASE,
)
_FROM_NATURAL_RE = re.compile(rf"\bfrom\s+({_YEAR})\b", re.IGNORECASE)
_SINGLE_YEAR_RE = re.compile(
    rf"(?:\b(?:in|during|for|of)\s+(?:the\s+)?({_YEAR})\b"
    rf"|\b({_YEAR})\s+(?:report|reports|paper|guide|manual|edition|release|survey|study)\b)",
    re.IGNORECASE,
)

_QUOTED_DOC_RE = re.compile(
    r"""\b(?:in|from|see|read|check|open)\s+(?:the\s+)?["“]([^"”]{2,100})["”]\s+"""
    r"(?:document|doc|report|guide|manual|paper|pdf|file)\b",
    re.IGNORECASE,
)
_DOC_LABEL_RE = re.compile(
    r"""\b(?:document|doc|report|guide|manual|paper)\s+["“]([^"”]{2,100})["”]""",
    re.IGNORECASE,
)
_CAPITALISED_DOC_RE = re.compile(
    r"\b(?:in|from)\s+the\s+"
    r"([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*){0,4})\s+"
    r"(?:report|guide|manual|paper|document)\b"
)


@dataclass(frozen=True, slots=True)
class FilterExtraction:
    """Query text with explicit tokens removed, plus extracted filters."""

    query: str
    filters: QueryFilters


def _match_values(match: re.Match[str]) -> list[str]:
    for group in match.groups()[:3]:
        if group is not None:
            value = group.strip()
            return [value] if value else []
    plain = match.groups()[3]
    if plain is None:
        return []
    return [part.strip() for part in plain.split(",") if part.strip()]


def _remove_directive(
    text: str,
    pattern: re.Pattern[str],
    destination: list[str],
) -> str:
    def replace(match: re.Match[str]) -> str:
        destination.extend(_match_values(match))
        return " "

    return pattern.sub(replace, text)


def _year_bounds(year: int) -> tuple[datetime, datetime]:
    return (
        datetime(year, 1, 1, tzinfo=UTC),
        datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=UTC),
    )


def _safe_period_bounds(value: str) -> tuple[datetime, datetime] | None:
    parts = value.split("-")
    try:
        if len(parts) == 1:
            return _year_bounds(int(parts[0]))
        if len(parts) == 2:
            year, month = int(parts[0]), int(parts[1])
            last_day = calendar.monthrange(year, month)[1]
            return (
                datetime(year, month, 1, tzinfo=UTC),
                datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=UTC),
            )
        year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
        return (
            datetime(year, month, day, tzinfo=UTC),
            datetime(year, month, day, 23, 59, 59, 999999, tzinfo=UTC),
        )
    except (ValueError, IndexError):
        return None


def _later(current: datetime | None, candidate: datetime) -> datetime:
    return candidate if current is None or candidate > current else current


def _earlier(current: datetime | None, candidate: datetime) -> datetime:
    return candidate if current is None or candidate < current else current


def extract_filters(text: str, *, infer: bool = True) -> FilterExtraction:
    """Extract payload filters from query text.

    Explicit directive tokens are always parsed and removed from the returned
    query.  When ``infer`` is true, natural constraints such as
    "in the 2023 report" become UTC date ranges and quoted/labelled document
    references become document-title filters.
    """

    doc_ids: list[str] = []
    doc_titles: list[str] = []
    source_types: list[str] = []
    tags: list[str] = []
    date_from: datetime | None = None
    date_to: datetime | None = None

    working = text
    working = _remove_directive(working, _TAG_RE, tags)
    working = _remove_directive(working, _DOC_ID_RE, doc_ids)
    working = _remove_directive(working, _DOCUMENT_RE, doc_titles)

    def remove_after(match: re.Match[str]) -> str:
        nonlocal date_from
        bounds = _safe_period_bounds(match.group(1))
        if bounds is not None:
            date_from = _later(date_from, bounds[0])
        return " "

    def remove_before(match: re.Match[str]) -> str:
        nonlocal date_to
        bounds = _safe_period_bounds(match.group(1))
        if bounds is not None:
            date_to = _earlier(date_to, bounds[1])
        return " "

    working = _AFTER_DIRECTIVE_RE.sub(remove_after, working)
    working = _BEFORE_DIRECTIVE_RE.sub(remove_before, working)

    if infer:
        for pattern in (_QUOTED_DOC_RE, _DOC_LABEL_RE, _CAPITALISED_DOC_RE):
            for match in pattern.finditer(working):
                title = match.group(1).strip()
                if title:
                    doc_titles.append(title)

        def replace_range(match: re.Match[str]) -> str:
            nonlocal date_from, date_to
            start = _safe_period_bounds(match.group(1))
            end = _safe_period_bounds(match.group(2))
            if start is not None and end is not None:
                date_from = _later(date_from, start[0])
                date_to = _earlier(date_to, end[1])
            return " "

        def replace_since(match: re.Match[str]) -> str:
            nonlocal date_from
            bounds = _safe_period_bounds(match.group(1))
            if bounds is not None:
                date_from = _later(date_from, bounds[0])
            return " "

        def replace_before(match: re.Match[str]) -> str:
            nonlocal date_to
            bounds = _safe_period_bounds(match.group(1))
            if bounds is not None:
                date_to = _earlier(
                    date_to,
                    datetime(bounds[0].year - 1, 12, 31, 23, 59, 59, 999999, tzinfo=UTC),
                )
            return " "

        def replace_from(match: re.Match[str]) -> str:
            nonlocal date_from
            bounds = _safe_period_bounds(match.group(1))
            if bounds is not None:
                date_from = _later(date_from, bounds[0])
            return " "

        working = _BETWEEN_RE.sub(replace_range, working)
        working = _FROM_TO_RE.sub(replace_range, working)
        working = _RANGE_DASH_RE.sub(replace_range, working)
        working = _SINCE_RE.sub(replace_since, working)
        working = _BEFORE_NATURAL_RE.sub(replace_before, working)
        working = _FROM_NATURAL_RE.sub(replace_from, working)

        single = _SINGLE_YEAR_RE.search(working)
        if single is not None:
            year_text = single.group(1) or single.group(2)
            bounds = _safe_period_bounds(year_text)
            if bounds is not None:
                date_from = _later(date_from, bounds[0])
                date_to = _earlier(date_to, bounds[1])

    working = re.sub(r"\s+", " ", working).strip()
    return FilterExtraction(
        query=working,
        filters=QueryFilters(
            doc_ids=doc_ids,
            doc_titles=doc_titles,
            source_types=source_types,
            tags=tags,
            date_from=date_from,
            date_to=date_to,
        ),
    )


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [str(item) for item in value if str(item).strip()]
    raise TypeError("filter values must be strings or lists of strings")


def parse_filters(value: QueryFilters | Mapping[str, Any] | None) -> QueryFilters:
    """Coerce structured UI filters into :class:`QueryFilters`.

    Accepted aliases include ``document``/``documents``/``doc_title``,
    ``doc_id``, ``tag``, ``source_type``, ``after``/``from`` and
    ``before``/``to``.  String values for list fields are wrapped in a list.
    Unknown keys are left for Pydantic to reject.
    """

    if value is None:
        return QueryFilters()
    if isinstance(value, QueryFilters):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("filters must be a QueryFilters or mapping")

    list_aliases: dict[str, tuple[str, ...]] = {
        "doc_ids": ("doc_ids", "doc_id"),
        "doc_titles": ("doc_titles", "doc_title", "documents", "document", "doc"),
        "source_types": ("source_types", "source_type", "sources", "source"),
        "tags": ("tags", "tag"),
    }
    date_aliases: dict[str, tuple[str, ...]] = {
        "date_from": ("date_from", "after", "from", "start_date", "since"),
        "date_to": ("date_to", "before", "to", "end_date", "until"),
    }

    data: dict[str, Any] = {}
    for target, aliases in list_aliases.items():
        collected: list[str] = []
        for alias in aliases:
            if alias in value:
                collected.extend(_as_list(value[alias]))
        if collected:
            data[target] = collected

    for target, aliases in date_aliases.items():
        for alias in aliases:
            candidate = value.get(alias)
            if candidate not in (None, ""):
                data[target] = candidate
                break

    known = {alias for aliases in list_aliases.values() for alias in aliases}
    known.update(alias for aliases in date_aliases.values() for alias in aliases)
    for key, item in value.items():
        if key not in known:
            data[str(key)] = item
    return QueryFilters(**data)


def merge_filters(*filters: QueryFilters) -> QueryFilters:
    """Union list filters and intersect date bounds."""

    doc_ids: list[str] = []
    doc_titles: list[str] = []
    source_types: list[str] = []
    tags: list[str] = []
    lower_bounds: list[datetime] = []
    upper_bounds: list[datetime] = []

    for item in filters:
        doc_ids.extend(item.doc_ids)
        doc_titles.extend(item.doc_titles)
        source_types.extend(item.source_types)
        tags.extend(item.tags)
        if item.date_from is not None:
            lower_bounds.append(item.date_from)
        if item.date_to is not None:
            upper_bounds.append(item.date_to)

    return QueryFilters(
        doc_ids=doc_ids,
        doc_titles=doc_titles,
        source_types=source_types,
        tags=tags,
        date_from=max(lower_bounds) if lower_bounds else None,
        date_to=min(upper_bounds) if upper_bounds else None,
    )
