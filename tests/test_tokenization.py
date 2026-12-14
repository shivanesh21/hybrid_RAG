from __future__ import annotations

import pytest

from hybrid_rag.chunking.tokenization import (
    count_tokens,
    split_sentences,
    split_text_by_tokens,
)


def test_count_tokens_is_zero_for_empty_text() -> None:
    assert count_tokens("") == 0
    assert count_tokens("   \n\t") == 0


def test_count_tokens_scales_with_text() -> None:
    short = count_tokens("Retrieval works.")
    long = count_tokens("Retrieval works. " * 5)
    assert short > 0
    assert long > short


def test_split_sentences_handles_abbreviations_and_decimals() -> None:
    text = "Dr. Smith arrived. The U.S. economy grew 3.5 percent. Done!"
    sentences = split_sentences(text)
    assert sentences == [
        "Dr. Smith arrived.",
        "The U.S. economy grew 3.5 percent.",
        "Done!",
    ]


def test_split_sentences_keeps_single_unpunctuated_sentence() -> None:
    assert split_sentences("No terminal punctuation here") == ["No terminal punctuation here"]
    assert split_sentences("   ") == []


def test_split_text_by_tokens_respects_budget() -> None:
    text = " ".join(f"word{index}" for index in range(40))
    pieces = split_text_by_tokens(text, 20)
    assert len(pieces) > 1
    assert " ".join(pieces) == text
    assert all(count_tokens(piece) <= 20 for piece in pieces[:-1])


def test_split_text_by_tokens_handles_oversized_word() -> None:
    pieces = split_text_by_tokens("supercalifragilisticexpialidocious", 2)
    assert len(pieces) > 1
    assert "".join(pieces) == "supercalifragilisticexpialidocious"


def test_split_text_by_tokens_rejects_non_positive_budget() -> None:
    with pytest.raises(ValueError, match="positive"):
        split_text_by_tokens("hello", 0)
