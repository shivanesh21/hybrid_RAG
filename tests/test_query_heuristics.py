from __future__ import annotations

from hybrid_rag.query import QueryType, analyze_query


def test_quoted_phrase_increases_sparse_weight() -> None:
    analysis = analyze_query('explain "reciprocal rank fusion"')
    assert analysis.quoted_phrases == 1
    assert analysis.query_type is QueryType.KEYWORD
    assert analysis.sparse_weight > analysis.dense_weight
    assert analysis.sparse_weight > 0.5


def test_code_and_identifiers_increase_sparse_weight() -> None:
    analysis = analyze_query("TypeError in query_processor.process()")
    assert analysis.code_tokens >= 2
    assert analysis.query_type is QueryType.CODE
    assert analysis.sparse_weight > analysis.dense_weight


def test_quotes_and_code_are_mixed() -> None:
    analysis = analyze_query('"hybrid search" with query_processor')
    assert analysis.code_tokens >= 1
    assert analysis.quoted_phrases == 1
    assert analysis.query_type is QueryType.MIXED
    assert analysis.sparse_weight > 0.5


def test_long_natural_question_favors_dense() -> None:
    analysis = analyze_query(
        "What are the main architectural differences between dense and sparse "
        "retrieval systems for long documents?"
    )
    assert analysis.is_long is True
    assert analysis.word_count >= 12
    assert analysis.query_type is QueryType.NATURAL
    assert analysis.dense_weight == 0.75
    assert analysis.sparse_weight == 0.25


def test_long_query_with_keyword_signal_is_mixed() -> None:
    analysis = analyze_query(
        'What does the documentation say about "reciprocal rank fusion" when '
        "combining dense and sparse retrieval results from different systems?"
    )
    assert analysis.is_long is True
    assert analysis.query_type is QueryType.MIXED
    assert analysis.sparse_weight > analysis.dense_weight


def test_short_natural_question_leans_dense() -> None:
    analysis = analyze_query("What is hybrid retrieval?")
    assert analysis.query_type is QueryType.NATURAL
    assert analysis.dense_weight == 0.55
    assert analysis.sparse_weight == 0.45


def test_short_keyword_query_leans_sparse() -> None:
    analysis = analyze_query("qdrant collection config")
    assert analysis.query_type is QueryType.KEYWORD
    assert analysis.dense_weight == 0.4
    assert analysis.sparse_weight == 0.6


def test_weights_always_sum_to_one() -> None:
    queries = [
        "",
        "hello",
        "What is it?",
        "a_very_long_identifier " * 20,
        'one "two" three four five six seven eight nine ten eleven twelve',
        "a 2023 report about BM25 and dense embeddings in hybrid retrieval",
    ]
    for query in queries:
        analysis = analyze_query(query)
        assert analysis.dense_weight + analysis.sparse_weight == 1.0
        assert 0.0 <= analysis.dense_weight <= 1.0
        assert 0.0 <= analysis.sparse_weight <= 1.0


def test_custom_long_query_threshold() -> None:
    query = "how does hybrid retrieval combine dense and sparse signals"
    assert analyze_query(query, long_query_words=20).is_long is False
    assert analyze_query(query, long_query_words=5).is_long is True
