"""Query-type heuristics for dense and sparse retrieval emphasis."""

from __future__ import annotations

import re

from hybrid_rag.query.models import QueryAnalysis, QueryType

_QUOTED_PHRASE_RE = re.compile(r'"[^"]+"|“[^”]+”|\'[^\']+\'')
_WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)

_QUESTION_RE = re.compile(
    r"^(?:what|how|why|when|where|which|who|whom|whose|can|could|does|do|did|"
    r"is|are|was|were|should|would|will|explain|describe|compare|summarize|"
    r"tell|show|list|find|give)\b|\?$",
    re.IGNORECASE,
)

_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"`[^`]+`"),  # inline code
    re.compile(r"\b[A-Za-z_][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b"),  # snake_case
    re.compile(r"\b[a-z]+(?:[A-Z][a-z0-9]*)+\b"),  # camelCase
    re.compile(r"\b[A-Z]{2,}[A-Z0-9_]*\b"),  # CONSTANT / acronym
    re.compile(r"\b\w+\(\)"),  # function call
    re.compile(r"\b\w+\.\w+\b"),  # dotted identifier
    re.compile(r"\b\w+/\w+\b"),  # path or MIME-like token
    re.compile(r"\b[\w.-]*\d[\w.-]*\b"),  # version / error code / identifier
    re.compile(r"::|->|=>|[{};=]"),
)


def _count_code_tokens(text: str) -> int:
    spans: list[tuple[int, int]] = []
    for pattern in _CODE_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(
                start < existing_end and end > existing_start
                for existing_start, existing_end in spans
            ):
                continue
            spans.append((start, end))
    return len(spans)


def analyze_query(query: str, *, long_query_words: int = 12) -> QueryAnalysis:
    """Classify ``query`` and return dense/sparse weights summing to 1.

    * quoted phrases and code-like identifiers increase BM25 emphasis;
    * long natural-language questions favor dense retrieval;
    * other queries start near a balanced mix, with short keyword-like
      queries leaning slightly toward BM25.
    """

    quoted_phrases = len(_QUOTED_PHRASE_RE.findall(query))
    code_tokens = _count_code_tokens(query)
    word_count = len(_WORD_RE.findall(query))
    is_long = word_count >= long_query_words
    keyword_signals = quoted_phrases + code_tokens

    if keyword_signals:
        sparse_weight = min(0.85, 0.5 + 0.12 * quoted_phrases + 0.08 * min(code_tokens, 4))
        if is_long:
            query_type = QueryType.MIXED
        elif code_tokens and not quoted_phrases:
            query_type = QueryType.CODE
        elif code_tokens:
            query_type = QueryType.MIXED
        else:
            query_type = QueryType.KEYWORD
    elif is_long:
        sparse_weight = 0.25
        query_type = QueryType.NATURAL
    elif _QUESTION_RE.search(query):
        sparse_weight = 0.45
        query_type = QueryType.NATURAL
    elif word_count <= 5:
        sparse_weight = 0.6
        query_type = QueryType.KEYWORD
    else:
        sparse_weight = 0.5
        query_type = QueryType.NATURAL

    rounded_sparse = round(sparse_weight, 4)
    rounded_dense = round(1.0 - rounded_sparse, 4)
    return QueryAnalysis(
        query_type=query_type,
        dense_weight=rounded_dense,
        sparse_weight=rounded_sparse,
        word_count=word_count,
        quoted_phrases=quoted_phrases,
        code_tokens=code_tokens,
        is_long=is_long,
    )
