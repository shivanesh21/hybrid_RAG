from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from hybrid_rag.chunking.tokenization import count_tokens
from hybrid_rag.context import (
    AssembledContext,
    ContextAssemblyService,
    ContextSettings,
    QdrantParentLoader,
    format_citation_header,
    heading_text,
    load_context_settings,
    make_snippet,
    render_passage,
    source_filename,
)
from hybrid_rag.reranking.models import RerankHit, RerankResult
from hybrid_rag.retrieval import RetrievalCandidate, RetrievalResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_candidate(
    index: int,
    *,
    text: str | None = None,
    doc_id: str = "doc-1",
    doc_title: str = "Manual",
    source: str | None = "/data/report.pdf",
    page_start: int | None = 1,
    heading_path: list[str] | None = None,
    parent_id: str | None = None,
    chunk_role: str | None = None,
    fused_score: float | None = None,
) -> RetrievalCandidate:
    return RetrievalCandidate(
        point_id=f"chunk-{index}",
        text=text if text is not None else f"passage number {index} about hybrid retrieval",
        doc_id=doc_id,
        doc_title=doc_title,
        source=source,
        parent_id=parent_id,
        chunk_role=chunk_role,
        page_start=page_start,
        heading_path=heading_path if heading_path is not None else ["Chapter 1", "Indexing"],
        dense_rank=index + 1,
        sparse_rank=index + 1,
        fused_score=float(index + 1) if fused_score is None else fused_score,
        labels=["keyword", "semantic"],
    )


class FakeParentLoader:
    def __init__(
        self,
        parents: Mapping[str, RetrievalCandidate] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.parents = dict(parents or {})
        self.error = error
        self.requested: list[list[str]] = []

    def load_parents(
        self,
        parent_ids: Sequence[str],
    ) -> Mapping[str, RetrievalCandidate]:
        self.requested.append(list(parent_ids))
        if self.error is not None:
            raise self.error
        return {pid: self.parents[pid] for pid in parent_ids if pid in self.parents}


def test_context_defaults_and_project_config() -> None:
    settings = ContextSettings()
    assert settings.token_budget == 3000
    assert settings.order_mode == "relevance"
    assert settings.use_parent_child is True
    assert settings.snippet_chars == 160

    loaded = load_context_settings(PROJECT_ROOT / "config.yaml")
    assert loaded.token_budget == 3000
    assert loaded.order_mode == "relevance"
    assert loaded.use_parent_child is True


def test_load_context_settings_yaml_and_env(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "context:\n"
        "  token_budget: 1200\n"
        "  order_mode: document_page\n"
        "  use_parent_child: false\n"
        "  snippet_chars: 80\n",
        encoding="utf-8",
    )
    settings = load_context_settings(path)
    assert settings.token_budget == 1200
    assert settings.order_mode == "document_page"
    assert settings.use_parent_child is False
    assert settings.snippet_chars == 80

    monkeypatch.setenv("HYBRID_RAG_CONTEXT_TOKEN_BUDGET", "2500")
    monkeypatch.setenv("HYBRID_RAG_CONTEXT_ORDER_MODE", "relevance")
    overridden = load_context_settings(path)
    assert overridden.token_budget == 2500
    assert overridden.order_mode == "relevance"


def test_invalid_context_settings_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        ContextSettings(token_budget=0)
    with pytest.raises(ValidationError):
        ContextSettings(snippet_chars=4)
    with pytest.raises(ValidationError):
        ContextSettings(order_mode="bad")  # type: ignore[arg-type]

    missing = tmp_path / "missing.yaml"
    with pytest.raises(FileNotFoundError):
        load_context_settings(missing)


def test_source_filename_and_heading_helpers() -> None:
    assert source_filename("/home/user/docs/report.pdf") == "report.pdf"
    assert source_filename("https://example.com/files/guide.pdf?x=1") == "guide.pdf"
    assert source_filename("C:\\docs\\manual.docx") == "manual.docx"
    assert source_filename("my%20report.pdf") == "my report.pdf"
    assert source_filename(None, fallback_title="FAQ", fallback_id="doc") == "FAQ"
    assert source_filename("", fallback_id="doc_123") == "doc_123"
    assert source_filename("", fallback_id="") == "unknown"
    assert heading_text(["Chapter 1", " 2.3 Indexing "]) == "Chapter 1 > 2.3 Indexing"


def test_citation_header_format_matches_required_shape() -> None:
    header = format_citation_header(
        "[1]",
        filename="report.pdf",
        page=12,
        heading="2.3 Indexing",
    )
    assert header == "[1] (Source: report.pdf, p.12, \u201c2.3 Indexing\u201d)"

    no_heading = format_citation_header("[2]", filename="faq.txt", page=None, heading="")
    assert no_heading == "[2] (Source: faq.txt)"

    rendered = render_passage(
        tag="[1]",
        filename="report.pdf",
        page=12,
        heading="2.3 Indexing",
        text="Chunk text",
    )
    assert rendered == ("[1] (Source: report.pdf, p.12, \u201c2.3 Indexing\u201d)\nChunk text")


def test_make_snippet_collapses_whitespace_and_truncates() -> None:
    assert make_snippet("one\n two\tthree", 50) == "one two three"
    snippet = make_snippet("alpha beta gamma delta", 14)
    assert snippet == "alpha beta\u2026"
    assert len(snippet) <= 14
    assert make_snippet("short", 0) == "short"


def test_assemble_assigns_stable_citations_and_citation_map() -> None:
    service = ContextAssemblyService(ContextSettings(token_budget=3000))
    candidates = [
        make_candidate(0, page_start=12, heading_path=["Chapter 2", "2.3 Indexing"]),
        make_candidate(1, page_start=3, heading_path=["Chapter 1"]),
    ]

    result = service.assemble("What is hybrid retrieval?", candidates)

    assert len(result.passages) == 2
    assert [p.tag for p in result.passages] == ["[1]", "[2]"]
    assert [p.citation_number for p in result.passages] == [1, 2]
    assert [p.relevance_rank for p in result.passages] == [1, 2]
    assert result.passages[0].chunk_id == "chunk-0"
    assert result.passages[0].source_filename == "report.pdf"
    assert result.passages[0].page == 12
    assert result.passages[0].heading == "Chapter 2 > 2.3 Indexing"
    assert result.passages[0].rendered.startswith(
        "[1] (Source: report.pdf, p.12, \u201cChapter 2 > 2.3 Indexing\u201d)\n"
    )
    assert list(result.citation_map) == ["[1]", "[2]"]
    first = result.citation_map["[1]"]
    assert first.tag == "[1]"
    assert first.chunk_id == "chunk-0"
    assert first.doc_id == "doc-1"
    assert first.page == 12
    assert first.source_filename == "report.pdf"
    assert first.heading == "Chapter 2 > 2.3 Indexing"
    assert first.snippet
    assert result.context_text == "\n\n".join(p.rendered for p in result.passages)
    assert result.used_tokens == sum(p.token_count for p in result.passages)
    assert result.remaining_tokens == 3000 - result.used_tokens
    assert result.query == "What is hybrid retrieval?"
    assert result.warnings == []
    assert result.parent_expansion is True


def test_token_budget_greedily_skips_oversized_and_continues() -> None:
    candidates = [
        make_candidate(0, text="alpha " * 30),
        make_candidate(1, text="very long middle passage " * 80),
        make_candidate(2, text="short tail"),
    ]
    unrestricted_service = ContextAssemblyService(ContextSettings(token_budget=100000))
    full = unrestricted_service.assemble("q", candidates)
    # First and third passages should fit into the budget exactly.
    budget = full.passages[0].token_count + full.passages[2].token_count

    service = ContextAssemblyService(ContextSettings(token_budget=budget))
    result = service.assemble("q", candidates)

    assert [p.chunk_id for p in result.passages] == ["chunk-0", "chunk-2"]
    # Tags are assigned after budgeting, compacting to [1], [2].
    assert [p.tag for p in result.passages] == ["[1]", "[2]"]
    assert result.dropped_for_budget == 1
    assert result.used_tokens <= budget
    assert result.token_budget == budget
    assert result.remaining_tokens == budget - result.used_tokens


def test_tiny_budget_returns_empty_context() -> None:
    service = ContextAssemblyService(ContextSettings(token_budget=1))
    result = service.assemble("q", [make_candidate(0)])
    assert result.passages == []
    assert result.context_text == ""
    assert result.citation_map == {}
    assert result.used_tokens == 0
    assert result.dropped_for_budget == 1
    assert result.remaining_tokens == 1


def test_parent_expansion_replaces_children_and_deduplicates_parents() -> None:
    parent = make_candidate(
        99,
        text="Full parent section text covering both child topics.",
        page_start=4,
        heading_path=["Chapter 2", "2.3 Indexing"],
        chunk_role="parent",
    )
    loader = FakeParentLoader({"parent-1": parent})
    service = ContextAssemblyService(
        ContextSettings(token_budget=5000, use_parent_child=True),
        parent_loader=loader,
    )
    children = [
        make_candidate(0, parent_id="parent-1", chunk_role="child"),
        make_candidate(1, doc_id="doc-2", source="/data/other.pdf"),
        make_candidate(2, parent_id="parent-1", chunk_role="child"),
    ]

    result = service.assemble("q", children)

    assert loader.requested == [["parent-1"]]
    assert [p.chunk_id for p in result.passages] == ["chunk-99", "chunk-1"]
    assert result.passages[0].replaced_child_ids == ["chunk-0", "chunk-2"]
    assert result.passages[0].text == parent.text
    assert result.passages[0].relevance_rank == 1
    assert result.parent_replacements == 2
    assert result.deduplicated == 1
    assert result.warnings == []


def test_parent_expansion_falls_back_to_child_when_parent_missing() -> None:
    loader = FakeParentLoader({})
    service = ContextAssemblyService(
        ContextSettings(token_budget=5000, use_parent_child=True),
        parent_loader=loader,
    )
    result = service.assemble(
        "q",
        [make_candidate(0, parent_id="missing-parent", chunk_role="child")],
    )
    assert [p.chunk_id for p in result.passages] == ["chunk-0"]
    assert result.parent_replacements == 0
    assert any("missing-parent" in warning for warning in result.warnings)


def test_parent_loader_failure_keeps_children_with_warning() -> None:
    loader = FakeParentLoader(error=RuntimeError("qdrant down"))
    service = ContextAssemblyService(
        ContextSettings(token_budget=5000, use_parent_child=True),
        parent_loader=loader,
    )
    result = service.assemble(
        "q",
        [make_candidate(0, parent_id="parent-1", chunk_role="child")],
    )
    assert [p.chunk_id for p in result.passages] == ["chunk-0"]
    assert any("Parent loading failed" in warning for warning in result.warnings)
    assert any("qdrant down" in warning for warning in result.warnings)


def test_parent_expansion_disabled_keeps_children_and_skips_loader() -> None:
    loader = FakeParentLoader({"parent-1": make_candidate(99)})
    service = ContextAssemblyService(
        ContextSettings(token_budget=5000, use_parent_child=False),
        parent_loader=loader,
    )
    result = service.assemble(
        "q",
        [
            make_candidate(0, parent_id="parent-1", chunk_role="child"),
            make_candidate(1, parent_id="parent-1", chunk_role="child"),
        ],
    )
    assert loader.requested == []
    assert [p.chunk_id for p in result.passages] == ["chunk-0", "chunk-1"]
    assert result.parent_expansion is False


def test_document_page_order_groups_docs_and_orders_pages() -> None:
    candidates = [
        make_candidate(0, doc_id="docB", page_start=5),
        make_candidate(1, doc_id="docA", page_start=8),
        make_candidate(2, doc_id="docA", page_start=2),
        make_candidate(3, doc_id="docB", page_start=1),
    ]
    service = ContextAssemblyService(ContextSettings(token_budget=10000, use_parent_child=False))

    relevance = service.assemble("q", candidates, order_mode="relevance")
    assert [p.chunk_id for p in relevance.passages] == [
        "chunk-0",
        "chunk-1",
        "chunk-2",
        "chunk-3",
    ]
    assert [p.relevance_rank for p in relevance.passages] == [1, 2, 3, 4]
    assert relevance.order_mode == "relevance"

    by_page = service.assemble("q", candidates, order_mode="document_page")
    assert [p.chunk_id for p in by_page.passages] == [
        "chunk-3",
        "chunk-0",
        "chunk-2",
        "chunk-1",
    ]
    assert [p.relevance_rank for p in by_page.passages] == [4, 1, 3, 2]
    assert by_page.order_mode == "document_page"


def test_assemble_retrieval_and_reranked_carry_scores_and_confidence() -> None:
    service = ContextAssemblyService(ContextSettings(token_budget=10000, use_parent_child=False))
    retrieval = RetrievalResult(
        query="retrieval q",
        candidates=[make_candidate(0, fused_score=0.1), make_candidate(1, fused_score=0.2)],
    )
    from_retrieval = service.assemble_retrieval(retrieval)
    assert from_retrieval.query == "retrieval q"
    assert [p.relevance_score for p in from_retrieval.passages] == [0.1, 0.2]

    reranked = RerankResult(
        query="reranked q",
        results=[
            RerankHit(candidate=make_candidate(1), rerank_score=2.5, rank=1),
            RerankHit(candidate=make_candidate(0), rerank_score=0.5, rank=2),
        ],
        top_k=2,
        candidate_count=2,
        best_score=2.5,
        score_threshold=3.0,
        low_confidence=True,
        reranker="cross_encoder",
    )
    from_rerank = service.assemble_reranked(reranked)
    assert from_rerank.query == "reranked q"
    assert [p.chunk_id for p in from_rerank.passages] == ["chunk-1", "chunk-0"]
    assert [p.relevance_score for p in from_rerank.passages] == [2.5, 0.5]
    assert from_rerank.low_confidence is True


def test_assemble_validates_overrides_and_score_length() -> None:
    service = ContextAssemblyService(ContextSettings())
    with pytest.raises(ValueError, match="token_budget"):
        service.assemble("q", [make_candidate(0)], token_budget=0)
    with pytest.raises(ValueError, match="order_mode"):
        service.assemble(
            "q",
            [make_candidate(0)],
            order_mode="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="scores"):
        service.assemble("q", [make_candidate(0)], scores=[1.0, 2.0])


def test_text_only_tokens_match_rendered_count() -> None:
    candidate = make_candidate(0, text="alpha beta gamma")
    result = ContextAssemblyService(
        ContextSettings(token_budget=1000, use_parent_child=False)
    ).assemble("q", [candidate])
    assert result.passages[0].token_count == count_tokens(result.passages[0].rendered)


class FakeRecord:
    def __init__(self, record_id: str, payload: dict[str, Any]) -> None:
        self.id = record_id
        self.payload = payload


class FakeRetrieveClient:
    def __init__(self, records: Mapping[str, dict[str, Any]]) -> None:
        self.records = records
        self.calls: list[dict[str, Any]] = []

    def retrieve(self, **kwargs: Any) -> list[FakeRecord]:
        self.calls.append(kwargs)
        return [
            FakeRecord(point_id, self.records[point_id])
            for point_id in kwargs["ids"]
            if point_id in self.records
        ]


def test_qdrant_parent_loader_maps_point_ids_and_payloads() -> None:
    parent_chunk_id = str(uuid.uuid4())
    client = FakeRetrieveClient(
        {
            parent_chunk_id: {
                "doc_id": "doc-1",
                "doc_title": "Manual",
                "page_start": 4,
                "heading_path": ["Chapter 2"],
                "text": "Parent section text",
                "source": "/docs/manual.pdf",
                "chunk_role": "parent",
            }
        }
    )
    loader = QdrantParentLoader(client, collection_name="docs")

    loaded = loader.load_parents([parent_chunk_id, parent_chunk_id])

    assert client.calls[0]["collection_name"] == "docs"
    assert client.calls[0]["ids"] == [parent_chunk_id]
    parent = loaded[parent_chunk_id]
    assert parent.point_id == parent_chunk_id
    assert parent.text == "Parent section text"
    assert parent.source == "/docs/manual.pdf"
    assert parent.chunk_role == "parent"
    assert parent.page_start == 4
    assert parent.heading_path == ["Chapter 2"]


def test_qdrant_parent_loader_empty_ids_skips_client() -> None:
    client = FakeRetrieveClient({})
    loader = QdrantParentLoader(client)
    assert loader.load_parents([]) == {}
    assert client.calls == []


def test_context_assembly_service_close_is_idempotent() -> None:
    service = ContextAssemblyService(ContextSettings(), parent_loader=FakeParentLoader())
    service.close()
    service.close()
    result: AssembledContext = service.assemble("q", [make_candidate(0)])
    assert len(result.passages) == 1
