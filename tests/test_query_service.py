from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from hybrid_rag.query import (
    ChatMessage,
    LLMQueryRewriter,
    ProcessedQuery,
    QueryProcessingError,
    QueryProcessor,
    QuerySettings,
    QueryType,
    VariantKind,
)


class ScriptedLLM:
    def __init__(self, *responses: str | Exception) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        self.calls.append(
            {
                "system": system,
                "user": user,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FixedRewriter:
    def __init__(self, rewritten: str) -> None:
        self.rewritten = rewritten
        self.calls: list[tuple[str, list[ChatMessage]]] = []

    def rewrite(self, query: str, history: list[ChatMessage]) -> str:
        self.calls.append((query, list(history)))
        return self.rewritten


def test_process_basic_query() -> None:
    processor = QueryProcessor(QuerySettings())
    processed = processor.process("  What   is hybrid retrieval?  ")
    assert isinstance(processed, ProcessedQuery)
    assert processed.original_query == "What is hybrid retrieval?"
    assert processed.standalone_query == "What is hybrid retrieval?"
    assert processed.dense_query_text == processed.standalone_query
    assert processed.sparse_query_text == processed.standalone_query
    assert processed.language == "en"
    assert processed.query_type is QueryType.NATURAL
    assert processed.dense_weight == 0.55
    assert processed.sparse_weight == 0.45
    assert processed.filters.is_empty()
    assert processed.variants == []
    assert processed.warnings == []


def test_process_accepts_mapping_history_without_llm_warns() -> None:
    processor = QueryProcessor(QuerySettings())
    processed = processor.process(
        "what about its limits?",
        history=[
            {"role": "user", "content": "Tell me about Qdrant."},
            {"role": "assistant", "content": "Qdrant is a vector database."},
        ],
    )
    assert processed.standalone_query == "what about its limits?"
    assert processed.warnings
    assert "no LLM configured" in processed.warnings[0]


def test_process_rejects_empty_query() -> None:
    processor = QueryProcessor(QuerySettings())
    with pytest.raises(QueryProcessingError, match="empty"):
        processor.process("   \n\t ")


def test_process_rejects_invalid_history_mapping() -> None:
    processor = QueryProcessor(QuerySettings())
    with pytest.raises(ValidationError):
        processor.process("query", history=[{"role": "tool", "content": "nope"}])


def test_process_caps_query_length() -> None:
    processor = QueryProcessor(QuerySettings(max_query_chars=64))
    processed = processor.process("word " * 100)
    assert len(processed.standalone_query) <= 64


def test_process_rewrites_followup_with_history() -> None:
    llm = ScriptedLLM("Standalone query: What are the limits of Qdrant in the 2023 report?")
    processor = QueryProcessor(QuerySettings(), llm_client=llm)
    history = [
        ChatMessage(role="user", content="Tell me about Qdrant."),
        ChatMessage(role="assistant", content="Qdrant is a vector database."),
    ]
    processed = processor.process("what about its limits in the 2023 report?", history=history)
    assert processed.standalone_query == "What are the limits of Qdrant in the 2023 report?"
    assert processed.dense_query_text == processed.standalone_query
    assert processed.sparse_query_text == processed.standalone_query
    assert processed.filters.date_from == datetime(2023, 1, 1, tzinfo=UTC)
    assert processed.filters.date_to == datetime(2023, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)
    assert len(llm.calls) == 1
    assert "Tell me about Qdrant." in llm.calls[0]["user"]
    assert "what about its limits in the 2023 report?" in llm.calls[0]["user"]


def test_process_rewrite_failure_falls_back_with_warning() -> None:
    llm = ScriptedLLM(RuntimeError("llm down"))
    processor = QueryProcessor(QuerySettings(), llm_client=llm)
    processed = processor.process(
        "what about its limits?",
        history=[{"role": "user", "content": "Tell me about Qdrant."}],
    )
    assert processed.standalone_query == "what about its limits?"
    assert any("Query rewrite failed" in warning for warning in processed.warnings)


def test_process_empty_rewrite_falls_back_with_warning() -> None:
    llm = ScriptedLLM("   ")
    processor = QueryProcessor(QuerySettings(), llm_client=llm)
    processed = processor.process(
        "what about its limits?",
        history=[{"role": "user", "content": "Tell me about Qdrant."}],
    )
    assert processed.standalone_query == "what about its limits?"
    assert any("empty" in warning for warning in processed.warnings)


def test_process_uses_injected_rewriter() -> None:
    rewriter = FixedRewriter("What are the limits of Qdrant's free tier?")
    processor = QueryProcessor(QuerySettings(), rewriter=rewriter)
    processed = processor.process(
        "what about its limits?",
        history=[{"role": "user", "content": "Tell me about Qdrant's free tier."}],
    )
    assert processed.standalone_query == "What are the limits of Qdrant's free tier?"
    assert len(rewriter.calls) == 1
    assert rewriter.calls[0][0] == "what about its limits?"
    assert processed.warnings == []


def test_process_rewrite_disabled_ignores_history_silently() -> None:
    rewriter = FixedRewriter("should not be used")
    processor = QueryProcessor(QuerySettings(rewrite_enabled=False), rewriter=rewriter)
    processed = processor.process(
        "what about its limits?",
        history=[{"role": "user", "content": "Tell me about Qdrant."}],
    )
    assert processed.standalone_query == "what about its limits?"
    assert rewriter.calls == []
    assert processed.warnings == []


def test_process_merges_extracted_and_ui_filters() -> None:
    processor = QueryProcessor(QuerySettings())
    processed = processor.process(
        "tag:inline explain in the 2023 report",
        filters={
            "document": "Manual",
            "doc_id": "doc_1",
            "tags": ["ui"],
            "date_from": "2023-06-01",
        },
    )
    assert processed.standalone_query == "explain in the 2023 report"
    assert processed.filters.tags == ["inline", "ui"]
    assert processed.filters.doc_titles == ["Manual"]
    assert processed.filters.doc_ids == ["doc_1"]
    assert processed.filters.date_from == datetime(2023, 6, 1, tzinfo=UTC)
    assert processed.filters.date_to == datetime(2023, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)


def test_process_multi_query_expansion() -> None:
    llm = ScriptedLLM(
        "\n".join(
            [
                "What are Qdrant's limits?",
                "1. What restrictions does Qdrant's free tier have?",
                "- Qdrant free tier limitations",
                "How much does Qdrant free tier allow?",
                "Extra ignored fourth",
            ]
        )
    )
    processor = QueryProcessor(
        QuerySettings(expansion_mode="multi_query", num_paraphrases=3),
        llm_client=llm,
    )
    processed = processor.process("What are Qdrant's limits?")
    assert len(processed.variants) == 3
    assert all(variant.kind is VariantKind.PARAPHRASE for variant in processed.variants)
    assert [variant.query for variant in processed.variants] == [
        "What restrictions does Qdrant's free tier have?",
        "Qdrant free tier limitations",
        "How much does Qdrant free tier allow?",
    ]
    assert processed.variants[0].dense_query_text == processed.variants[0].query
    assert processed.variants[0].sparse_query_text == processed.variants[0].query
    assert len(llm.calls) == 1
    assert "3 alternative search queries" in llm.calls[0]["user"]


def test_process_hyde_expansion() -> None:
    llm = ScriptedLLM("Qdrant's free tier allows one node with limited storage and no SLA.")
    processor = QueryProcessor(
        QuerySettings(expansion_mode="hyde"),
        llm_client=llm,
    )
    processed = processor.process("What is included in Qdrant's free tier?")
    assert len(processed.variants) == 1
    variant = processed.variants[0]
    assert variant.kind is VariantKind.HYDE
    assert variant.query == ("Qdrant's free tier allows one node with limited storage and no SLA.")
    assert variant.dense_query_text == variant.query
    assert variant.sparse_query_text is None
    assert "hypothetical" in llm.calls[0]["system"].lower()


def test_process_expansion_without_llm_warns() -> None:
    processor = QueryProcessor(QuerySettings(expansion_mode="multi_query"))
    processed = processor.process("What is hybrid retrieval?")
    assert processed.variants == []
    assert any("no LLM configured" in warning for warning in processed.warnings)


def test_process_expansion_failure_warns() -> None:
    llm = ScriptedLLM(RuntimeError("timeout"))
    processor = QueryProcessor(QuerySettings(expansion_mode="hyde"), llm_client=llm)
    processed = processor.process("What is hybrid retrieval?")
    assert processed.variants == []
    assert any("Query expansion (hyde) failed" in warning for warning in processed.warnings)


def test_process_expansion_empty_paraphrases_warns() -> None:
    llm = ScriptedLLM("What is hybrid retrieval?")
    processor = QueryProcessor(QuerySettings(expansion_mode="multi_query"), llm_client=llm)
    processed = processor.process("What is hybrid retrieval?")
    assert processed.variants == []
    assert any("no paraphrases" in warning for warning in processed.warnings)


def test_process_language_detection_disabled_uses_default() -> None:
    processor = QueryProcessor(
        QuerySettings(language_detection_enabled=False, default_language="de")
    )
    processed = processor.process("What is hybrid retrieval?")
    assert processed.language == "de"


def test_context_manager_closes_owned_llm() -> None:
    class ClosableLLM:
        def __init__(self) -> None:
            self.closed = False

        def complete(
            self,
            *,
            system: str,
            user: str,
            max_tokens: int,
            temperature: float,
        ) -> str:
            return "ok"

        def close(self) -> None:
            self.closed = True

    llm = ClosableLLM()
    processor = QueryProcessor(QuerySettings(), llm_client=llm)
    with processor:
        pass
    # Injected clients are owned by the caller.
    assert llm.closed is False


def test_llm_query_rewriter_used_by_default() -> None:
    llm = ScriptedLLM("Standalone rewritten query")
    settings = QuerySettings()
    processor = QueryProcessor(settings, llm_client=llm)
    assert isinstance(processor.rewriter, LLMQueryRewriter)
    processed = processor.process(
        "follow up",
        history=[{"role": "user", "content": "earlier question"}],
    )
    assert processed.standalone_query == "Standalone rewritten query"
