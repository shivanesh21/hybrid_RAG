from __future__ import annotations

from hybrid_rag.ingestion.normalization import (
    ends_sentence,
    line_signature,
    looks_like_page_number,
    merge_continuation,
    normalize_block_text,
    normalize_code,
    normalize_list,
    normalize_text,
    rows_to_markdown,
)


def test_normalize_text_unicode_whitespace_and_controls() -> None:
    text = "  The \ufb01rst\tline\u00a0has\u200b control\x00 chars.  "
    assert normalize_text(text) == "The first line has control chars."


def test_normalize_text_repairs_hyphenated_line_breaks() -> None:
    assert normalize_text("informa-\ntion retrieval") == "information retrieval"
    # Only lowercase continuations are treated as hyphenation.
    assert normalize_text("state-\nOf-the-art") == "state- Of-the-art"


def test_normalize_text_joins_soft_wrapped_lines() -> None:
    assert normalize_text("one\ntwo\n\nthree") == "one two three"


def test_normalize_code_preserves_indentation() -> None:
    text = "\n\nif True:\n    print('x')   \n\n"
    assert normalize_code(text) == "if True:\n    print('x')"


def test_normalize_list_preserves_nesting() -> None:
    text = "- one\n  - nested\n    continuation\n"
    assert normalize_list(text) == "- one\n  - nested\n    continuation"


def test_normalize_block_text_dispatches_by_type() -> None:
    assert normalize_block_text("paragraph", "a\nb") == "a b"
    assert normalize_block_text("list", "- a\n  - b") == "- a\n  - b"
    assert normalize_block_text("code", "x = 1\n    y = 2") == "x = 1\n    y = 2"


def test_ends_sentence_and_continuation() -> None:
    assert ends_sentence("This is complete.")
    assert ends_sentence('He said "done."')
    assert not ends_sentence("This continues")
    assert merge_continuation("informa-", "tion works") == "information works"
    assert merge_continuation("continues", "here") == "continues here"


def test_header_signature_normalizes_page_numbers() -> None:
    assert line_signature("Page 12 of 40") == line_signature("Page 3 of 40")
    assert line_signature("  Running   Header ") == "running header"


def test_page_number_detection() -> None:
    assert looks_like_page_number("Page 3 of 10")
    assert looks_like_page_number("- 12 -")
    assert looks_like_page_number("iv")
    assert not looks_like_page_number("Chapter 4")


def test_rows_to_markdown_escapes_and_pads() -> None:
    markdown = rows_to_markdown([["Name", "Value"], ["a|b", None], ["c"]])
    assert markdown == ("| Name | Value |\n" "| --- | --- |\n" "| a\\|b |  |\n" "| c |  |")
    assert rows_to_markdown([]) == ""
    assert rows_to_markdown([[None, ""]]) == ""
