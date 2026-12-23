"""Optional multi-query paraphrasing and HyDE passage generation."""

from __future__ import annotations

import re

from hybrid_rag.query.errors import QueryProcessingError
from hybrid_rag.query.llm import ChatClient

_PARAPHRASE_SYSTEM = (
    "You generate alternative search queries for a retrieval system. "
    "Return one alternative query per line, with no numbering, bullets or commentary. "
    "Keep the user's language and preserve exact names and identifiers."
)
_HYDE_SYSTEM = (
    "Write a short, factual hypothetical passage that directly answers the question. "
    "The passage will be embedded for dense retrieval, so use clear declarative prose. "
    "Return only the passage."
)

_LIST_MARKER_RE = re.compile(r"^(?:[-*•]|\d+[.)])\s*")
_HYDE_LABEL_RE = re.compile(
    r"^(?:hypothetical\s+(?:answer|passage)|answer)\s*:\s*",
    re.IGNORECASE,
)


def _clean_line(line: str) -> str:
    text = line.strip()
    text = _LIST_MARKER_RE.sub("", text)
    text = text.strip().strip("\"'`“”")
    return re.sub(r"\s+", " ", text).strip()


def generate_paraphrases(
    query: str,
    client: ChatClient,
    *,
    count: int = 3,
    max_tokens: int = 256,
    temperature: float = 0.3,
) -> list[str]:
    """Generate up to ``count`` distinct paraphrases of ``query``."""

    if count < 1:
        raise ValueError("count must be at least 1")
    prompt = f"Question: {query}\nGenerate {count} alternative search queries, one per line."
    raw = client.complete(
        system=_PARAPHRASE_SYSTEM,
        user=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    seen = {" ".join(query.lower().split())}
    results: list[str] = []
    for line in raw.splitlines():
        candidate = _clean_line(line)
        key = " ".join(candidate.lower().split())
        if not candidate or key in seen:
            continue
        seen.add(key)
        results.append(candidate)
        if len(results) >= count:
            break
    return results


def generate_hyde_passage(
    query: str,
    client: ChatClient,
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
) -> str:
    """Generate a hypothetical answer passage for dense-only HyDE search."""

    prompt = f"Question: {query}\nHypothetical answer passage:"
    raw = client.complete(
        system=_HYDE_SYSTEM,
        user=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    passage = re.sub(r"\s+", " ", raw).strip()
    passage = _HYDE_LABEL_RE.sub("", passage).strip().strip("\"'`“”").strip()
    if not passage:
        raise QueryProcessingError("LLM returned an empty HyDE passage")
    return passage
