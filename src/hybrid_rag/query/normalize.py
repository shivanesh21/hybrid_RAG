"""Query normalization and language detection."""

from __future__ import annotations

import re
import threading
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")

_DETECTOR_LOCK = threading.Lock()
_DETECTOR_READY = False


def normalize_query(text: str, *, max_chars: int = 2000) -> str:
    """Trim and collapse whitespace, then cap the query length.

    Unicode is normalized to NFC.  Case, punctuation and quoted phrases are
    preserved because identifiers and exact phrases matter for sparse search.
    """

    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")

    normalized = unicodedata.normalize("NFC", text)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    if len(normalized) <= max_chars:
        return normalized

    candidate = normalized[:max_chars]
    if not normalized[max_chars].isspace() and not candidate[-1].isspace():
        boundary = candidate.rfind(" ")
        if boundary >= max_chars // 2:
            candidate = candidate[:boundary]
    return candidate.rstrip()


def detect_language(text: str, *, fallback: str = "unknown") -> str:
    """Return an ISO 639-1 language code using ``langdetect``.

    Detection is deterministic (a fixed seed is set once).  Empty or very
    ambiguous input falls back to ``fallback``.
    """

    stripped = text.strip()
    if not stripped:
        return fallback

    from langdetect import DetectorFactory, detect  # type: ignore[import-untyped]

    global _DETECTOR_READY
    with _DETECTOR_LOCK:
        if not _DETECTOR_READY:
            DetectorFactory.seed = 0
            _DETECTOR_READY = True
        try:
            language = str(detect(stripped))
        except Exception:
            return fallback
    return language or fallback
