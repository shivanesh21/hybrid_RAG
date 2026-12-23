from __future__ import annotations

import pytest

from hybrid_rag.query import detect_language, normalize_query


def test_normalize_query_trims_and_collapses_whitespace() -> None:
    assert normalize_query("  What   is\thotmail?\n ") == "What is hotmail?"


def test_normalize_query_preserves_case_punctuation_and_identifiers() -> None:
    raw = '  Why does "BAAI/bge-base-en-v1.5" use cosine distance?  '
    assert normalize_query(raw) == 'Why does "BAAI/bge-base-en-v1.5" use cosine distance?'


def test_normalize_query_applies_nfc() -> None:
    assert normalize_query("cafe\u0301") == "caf\u00e9"


def test_normalize_query_caps_at_word_boundary() -> None:
    result = normalize_query("alpha beta gamma delta", max_chars=12)
    assert result == "alpha beta"
    assert len(result) <= 12


def test_normalize_query_hard_caps_long_token() -> None:
    result = normalize_query("abcdefghijklmnopqrstuvwxyz", max_chars=10)
    assert result == "abcdefghij"
    assert len(result) == 10


def test_normalize_query_rejects_invalid_max_chars() -> None:
    with pytest.raises(ValueError, match="max_chars"):
        normalize_query("query", max_chars=0)


def test_detect_language_english() -> None:
    assert detect_language("What is hybrid retrieval?") == "en"


def test_detect_language_french() -> None:
    assert detect_language("Bonjour, comment allez-vous aujourd'hui ?") == "fr"


def test_detect_language_empty_uses_fallback() -> None:
    assert detect_language("   ") == "unknown"
    assert detect_language("", fallback="en") == "en"
