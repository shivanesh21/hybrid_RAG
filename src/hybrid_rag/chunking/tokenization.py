"""Deterministic token estimation and sentence segmentation.

Chunk sizes are expressed in tokens.  A lightweight word-length heuristic is
used so sizing works offline and produces identical results across machines:
each alphanumeric token costs one token per four characters (minimum one),
while punctuation costs one token.

Sentence segmentation prefers NLTK's Punkt model when its data is installed
and falls back to a conservative regular-expression splitter that understands
common abbreviations and decimals.
"""

from __future__ import annotations

import math
import re

_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+(?:[.,]\d+)*|[^\sA-Za-z\d]")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?\u2026])\s+(?=[\"'(\[]?[A-Z0-9\u00c0-\u024f])")
_CJK_BOUNDARY_RE = re.compile(r"(?<=[\u3002\uff01\uff1f])")
_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "fig.",
    "figs.",
    "no.",
    "nos.",
    "eq.",
    "eqs.",
    "al.",
    "inc.",
    "ltd.",
    "st.",
    "jr.",
    "sr.",
    "u.s.",
    "u.k.",
    "approx.",
    "dept.",
    "vol.",
    "pp.",
    "p.",
)


def count_tokens(text: str) -> int:
    """Return an approximate sub-word token count for ``text``."""

    total = 0
    for match in _TOKEN_RE.finditer(text):
        token = match.group()
        if token[0].isalnum():
            total += max(1, math.ceil(len(token) / 4))
        else:
            total += 1
    return total


def split_text_by_tokens(text: str, max_tokens: int) -> list[str]:
    """Split ``text`` on word boundaries into pieces of at most ``max_tokens``."""

    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    stripped = text.strip()
    if not stripped:
        return []

    pieces: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for word in stripped.split():
        word_tokens = count_tokens(word)
        if word_tokens > max_tokens:
            if current:
                pieces.append(" ".join(current))
                current = []
                current_tokens = 0
            pieces.extend(_split_long_word(word, max_tokens))
            continue
        if current and current_tokens + word_tokens > max_tokens:
            pieces.append(" ".join(current))
            current = []
            current_tokens = 0
        current.append(word)
        current_tokens += word_tokens

    if current:
        pieces.append(" ".join(current))
    return pieces


def _split_long_word(word: str, max_tokens: int) -> list[str]:
    chunk_chars = max(1, max_tokens * 4)
    return [word[start : start + chunk_chars] for start in range(0, len(word), chunk_chars)]


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences, using NLTK when its data is available."""

    stripped = text.strip()
    if not stripped:
        return []

    nltk_sentences = _nltk_sentences(stripped)
    if nltk_sentences:
        return nltk_sentences
    return _regex_sentences(stripped)


def _nltk_sentences(text: str) -> list[str] | None:
    try:
        from nltk.tokenize import sent_tokenize  # type: ignore[import-untyped]
    except ImportError:
        return None
    try:
        raw = sent_tokenize(text)
    except LookupError:
        # punkt/punkt_tab model is not installed; use the regex fallback.
        return None
    except Exception:
        return None
    sentences = [str(sentence).strip() for sentence in raw if str(sentence).strip()]
    return sentences or None


def _protect_abbreviations(text: str) -> str:
    protected = text
    for abbreviation in _ABBREVIATIONS:
        pattern = re.compile(
            rf"(?<!\w){re.escape(abbreviation)}(?!\w)",
            re.IGNORECASE,
        )
        protected = pattern.sub(lambda match: match.group(0).replace(".", "\u2024"), protected)
    # Decimal points and version numbers are not sentence boundaries.
    return re.sub(r"(?<=\d)\.(?=\d)", "\u2024", protected)


def _regex_sentences(text: str) -> list[str]:
    protected = _protect_abbreviations(text)
    sentences: list[str] = []
    for part in _SENTENCE_BOUNDARY_RE.split(protected):
        restored = part.replace("\u2024", ".").strip()
        if not restored:
            continue
        for sub in _CJK_BOUNDARY_RE.split(restored):
            sub = sub.strip()
            if sub:
                sentences.append(sub)
    return sentences
