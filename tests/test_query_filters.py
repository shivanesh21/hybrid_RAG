from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError
from qdrant_client import models

from hybrid_rag.query import (
    QueryFilters,
    extract_filters,
    merge_filters,
    parse_filters,
)


def test_extract_explicit_tags_and_remove_tokens() -> None:
    extraction = extract_filters('find tag:rag tag:"machine learning" tags:search,index notes')
    assert extraction.query == "find notes"
    assert extraction.filters.tags == ["rag", "machine learning", "search", "index"]


def test_extract_explicit_document_directives() -> None:
    extraction = extract_filters('doc_id:doc_123 document:"Qdrant Manual" explain indexing')
    assert extraction.query == "explain indexing"
    assert extraction.filters.doc_ids == ["doc_123"]
    assert extraction.filters.doc_titles == ["Qdrant Manual"]


def test_extract_explicit_date_range() -> None:
    extraction = extract_filters("errors after:2023-01-01 before:2024-06-30")
    assert extraction.query == "errors"
    assert extraction.filters.date_from == datetime(2023, 1, 1, tzinfo=UTC)
    assert extraction.filters.date_to == datetime(2024, 6, 30, 23, 59, 59, 999999, tzinfo=UTC)


def test_extract_explicit_year_and_month_directives() -> None:
    year = extract_filters("notes from:2023")
    assert year.filters.date_from == datetime(2023, 1, 1, tzinfo=UTC)
    assert year.filters.date_to is None

    month = extract_filters("notes before:2023-02")
    assert month.filters.date_to == datetime(2023, 2, 28, 23, 59, 59, 999999, tzinfo=UTC)


def test_infer_year_from_report_phrase() -> None:
    extraction = extract_filters("what did the study find in the 2023 report?")
    assert extraction.filters.date_from == datetime(2023, 1, 1, tzinfo=UTC)
    assert extraction.filters.date_to == datetime(2023, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)


def test_infer_natural_date_ranges() -> None:
    between = extract_filters("compare results between 2021 and 2023")
    assert between.filters.date_from == datetime(2021, 1, 1, tzinfo=UTC)
    assert between.filters.date_to == datetime(2023, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)

    from_to = extract_filters("summarize from 2022 to 2024")
    assert from_to.filters.date_from == datetime(2022, 1, 1, tzinfo=UTC)
    assert from_to.filters.date_to == datetime(2024, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)

    dashed = extract_filters("summarize 2020\u20132022")
    assert dashed.filters.date_from == datetime(2020, 1, 1, tzinfo=UTC)
    assert dashed.filters.date_to == datetime(2022, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)


def test_infer_since_and_before() -> None:
    since = extract_filters("updates since 2020")
    assert since.filters.date_from == datetime(2020, 1, 1, tzinfo=UTC)
    assert since.filters.date_to is None

    before = extract_filters("history before 2024")
    assert before.filters.date_from is None
    assert before.filters.date_to == datetime(2023, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)


def test_infer_document_titles() -> None:
    quoted = extract_filters('read the "Security Guide" document')
    assert quoted.filters.doc_titles == ["Security Guide"]

    labelled = extract_filters('open document "Qdrant Manual"')
    assert labelled.filters.doc_titles == ["Qdrant Manual"]

    named = extract_filters("find it in the Qdrant report")
    assert named.filters.doc_titles == ["Qdrant"]


def test_infer_disabled_keeps_natural_constraints_out() -> None:
    extraction = extract_filters("what changed in the 2023 report?", infer=False)
    assert extraction.filters.is_empty()
    assert extraction.query == "what changed in the 2023 report?"


def test_invalid_explicit_date_is_ignored() -> None:
    extraction = extract_filters("notes after:2023-99-99")
    assert extraction.query == "notes"
    assert extraction.filters.date_from is None


def test_parse_filters_aliases() -> None:
    filters = parse_filters(
        {
            "document": "Manual",
            "doc_id": "doc_1",
            "tag": ["rag", "hybrid"],
            "source_type": "pdf",
            "after": "2023-01-01",
            "before": "2023-12-31",
        }
    )
    assert filters.doc_titles == ["Manual"]
    assert filters.doc_ids == ["doc_1"]
    assert filters.tags == ["rag", "hybrid"]
    assert filters.source_types == ["pdf"]
    assert filters.date_from == datetime(2023, 1, 1, tzinfo=UTC)
    assert filters.date_to == datetime(2023, 12, 31, tzinfo=UTC)


def test_parse_filters_identity_and_empty() -> None:
    existing = QueryFilters(tags=["rag"])
    assert parse_filters(existing) is existing
    assert parse_filters(None) == QueryFilters()


def test_parse_filters_rejects_bad_input() -> None:
    with pytest.raises(TypeError, match="mapping"):
        parse_filters(["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        parse_filters({"unknown": "value"})


def test_merge_filters_unions_lists_and_tightens_dates() -> None:
    merged = merge_filters(
        QueryFilters(tags=["rag"], doc_ids=["a"], date_from=datetime(2022, 1, 1, tzinfo=UTC)),
        QueryFilters(
            tags=["RAG", "hybrid"],
            doc_ids=["b"],
            date_from=datetime(2023, 1, 1, tzinfo=UTC),
            date_to=datetime(2023, 6, 1, tzinfo=UTC),
        ),
    )
    assert merged.tags == ["rag", "hybrid"]
    assert merged.doc_ids == ["a", "b"]
    assert merged.date_from == datetime(2023, 1, 1, tzinfo=UTC)
    assert merged.date_to == datetime(2023, 6, 1, tzinfo=UTC)


def test_query_filters_validate_date_order() -> None:
    with pytest.raises(ValidationError, match="date_from"):
        QueryFilters(
            date_from=datetime(2024, 1, 1, tzinfo=UTC),
            date_to=datetime(2023, 1, 1, tzinfo=UTC),
        )


def test_query_filters_treats_naive_dates_as_utc() -> None:
    filters = QueryFilters(date_from=datetime(2023, 1, 1))
    assert filters.date_from == datetime(2023, 1, 1, tzinfo=UTC)


def test_to_qdrant_filter_empty_returns_none() -> None:
    assert QueryFilters().to_qdrant_filter() is None


def test_to_qdrant_filter_builds_payload_conditions() -> None:
    filters = QueryFilters(
        doc_ids=["doc_1"],
        doc_titles=["Manual"],
        source_types=["pdf"],
        tags=["rag", "hybrid"],
        date_from=datetime(2023, 1, 1, tzinfo=UTC),
        date_to=datetime(2023, 12, 31, 23, 59, 59, tzinfo=UTC),
    )
    result = filters.to_qdrant_filter()
    assert isinstance(result, models.Filter)
    assert result.must is not None
    assert len(result.must) == 5
    keys = [condition.key for condition in result.must]
    assert keys == ["doc_id", "doc_title", "source_type", "tags", "created_at"]

    tags_condition = result.must[3]
    assert tags_condition.match == models.MatchAny(any=["rag", "hybrid"])
    date_condition = result.must[4]
    assert date_condition.range is not None
    assert date_condition.range.gte == datetime(2023, 1, 1, tzinfo=UTC)
    assert date_condition.range.lte == datetime(2023, 12, 31, 23, 59, 59, tzinfo=UTC)
