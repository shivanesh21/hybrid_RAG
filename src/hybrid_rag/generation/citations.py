"""Citation marker parsing, validation and source-card assembly."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from hybrid_rag.context.models import CitationEntry
from hybrid_rag.generation.models import SourceCard

_CITATION_RE = re.compile(r"\[(\d+)\]")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([.,;:!?])")


@dataclass(slots=True)
class CitationProcessingResult:
    """Cleaned answer plus valid source cards and invalid marker tags."""

    answer: str
    citations: list[SourceCard] = field(default_factory=list)
    invalid_tags: list[str] = field(default_factory=list)
    valid_tags: list[str] = field(default_factory=list)


def source_card_from_entry(entry: CitationEntry) -> SourceCard:
    """Convert a Module 7 citation-map entry into a UI source card."""

    return SourceCard(
        tag=entry.tag,
        chunk_id=entry.chunk_id,
        doc_id=entry.doc_id,
        page=entry.page,
        source_filename=entry.source_filename,
        heading=entry.heading,
        snippet=entry.snippet,
    )


def process_citations(
    text: str,
    citation_map: Mapping[str, CitationEntry],
) -> CitationProcessingResult:
    """Keep markers that map to retrieved chunks, remove invalid ones.

    Matching source cards are returned in first-appearance order.  Invalid
    markers such as ``[9]`` are removed and spaces around the removal tidied.
    """

    invalid_tags: list[str] = []
    valid_tags: list[str] = []

    def replace(match: re.Match[str]) -> str:
        tag = match.group(0)
        if tag not in citation_map:
            invalid_tags.append(tag)
            return ""
        if tag not in valid_tags:
            valid_tags.append(tag)
        return tag

    cleaned = _CITATION_RE.sub(replace, text)
    cleaned = _HORIZONTAL_SPACE_RE.sub(" ", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = "\n".join(line.rstrip() for line in cleaned.splitlines()).strip()

    citations = [
        source_card_from_entry(citation_map[tag]) for tag in valid_tags if tag in citation_map
    ]
    return CitationProcessingResult(
        answer=cleaned,
        citations=citations,
        invalid_tags=invalid_tags,
        valid_tags=valid_tags,
    )
