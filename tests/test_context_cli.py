from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

from hybrid_rag import context_cli
from hybrid_rag.context.models import AssembledContext, CitationEntry, ContextPassage
from hybrid_rag.reranking.models import RerankHit, RerankResult
from hybrid_rag.retrieval import RetrievalCandidate, RetrievalResult


def write_config(tmp_path: Path, content: str = "") -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def make_candidate() -> RetrievalCandidate:
    return RetrievalCandidate(
        point_id="p1",
        text="Hybrid retrieval combines dense and sparse search.",
        doc_id="doc-1",
        doc_title="Manual",
        source="/docs/manual.pdf",
        page_start=12,
        heading_path=["Chapter 2", "2.3 Indexing"],
        dense_rank=1,
        sparse_rank=1,
        fused_score=0.03,
        labels=["keyword", "semantic"],
    )


def make_retrieval(query: str) -> RetrievalResult:
    return RetrievalResult(query=query, candidates=[make_candidate()])


def make_reranked(query: str) -> RerankResult:
    return RerankResult(
        query=query,
        results=[RerankHit(candidate=make_candidate(), rerank_score=1.25, rank=1)],
        top_k=1,
        candidate_count=1,
        best_score=1.25,
        score_threshold=0.0,
        low_confidence=False,
        reranker="cross_encoder",
    )


def make_assembled(query: str) -> AssembledContext:
    rendered = (
        "[1] (Source: manual.pdf, p.12, \u201cChapter 2 > 2.3 Indexing\u201d)\n"
        "Hybrid retrieval combines dense and sparse search."
    )
    return AssembledContext(
        query=query,
        context_text=rendered,
        passages=[
            ContextPassage(
                tag="[1]",
                citation_number=1,
                chunk_id="p1",
                point_id="p1",
                doc_id="doc-1",
                doc_title="Manual",
                source="/docs/manual.pdf",
                source_filename="manual.pdf",
                page=12,
                heading_path=["Chapter 2", "2.3 Indexing"],
                heading="Chapter 2 > 2.3 Indexing",
                text="Hybrid retrieval combines dense and sparse search.",
                rendered=rendered,
                token_count=10,
                relevance_rank=1,
                relevance_score=1.25,
            )
        ],
        citation_map={
            "[1]": CitationEntry(
                tag="[1]",
                chunk_id="p1",
                doc_id="doc-1",
                page=12,
                snippet="Hybrid retrieval combines dense and sparse search.",
                source_filename="manual.pdf",
                heading="Chapter 2 > 2.3 Indexing",
            )
        },
        used_tokens=10,
        token_budget=3000,
        remaining_tokens=2990,
        order_mode="relevance",
        parent_expansion=True,
    )


class FakeQueryProcessor:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def __enter__(self) -> FakeQueryProcessor:
        return self

    def __exit__(self, *exc_info: object) -> None:
        pass

    def process(self, query: str) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(standalone_query=query)


class FakeRetrievalService:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def __enter__(self) -> FakeRetrievalService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        pass

    def retrieve(self, processed: Any) -> RetrievalResult:
        return make_retrieval(processed.standalone_query)


class FakeRerankingService:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def __enter__(self) -> FakeRerankingService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        pass

    def rerank_result(self, retrieval: RetrievalResult) -> RerankResult:
        return make_reranked(retrieval.query)


class FakeContextAssemblyService:
    instances: ClassVar[list[FakeContextAssemblyService]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.closed = False
        FakeContextAssemblyService.instances.append(self)

    def __enter__(self) -> FakeContextAssemblyService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.closed = True

    def assemble_reranked(self, reranked: RerankResult) -> AssembledContext:
        settings = self.kwargs["settings"]
        return make_assembled(reranked.query).model_copy(
            update={
                "order_mode": settings.order_mode,
                "token_budget": settings.token_budget,
                "remaining_tokens": settings.token_budget - 10,
                "parent_expansion": settings.use_parent_child,
            }
        )


def patch_pipeline(monkeypatch: Any) -> None:
    FakeContextAssemblyService.instances = []
    monkeypatch.setattr(context_cli, "QueryProcessor", FakeQueryProcessor)
    monkeypatch.setattr(context_cli, "RetrievalService", FakeRetrievalService)
    monkeypatch.setattr(context_cli, "RerankingService", FakeRerankingService)
    monkeypatch.setattr(context_cli, "ContextAssemblyService", FakeContextAssemblyService)


def test_context_cli_help_lists_entry_point() -> None:
    help_text = context_cli.build_parser().format_help()
    assert "hybrid-rag-context" in help_text
    assert "--token-budget" in help_text
    assert "--order-mode" in help_text
    assert "--no-parent-child" in help_text


def test_context_cli_json_output(tmp_path: Path, capsys: Any, monkeypatch: Any) -> None:
    patch_pipeline(monkeypatch)
    config = write_config(tmp_path)
    assert (
        context_cli.main(["What", "is", "hybrid", "retrieval?", "--config", str(config), "--json"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["query"] == "What is hybrid retrieval?"
    assert payload["used_tokens"] == 10
    assert payload["token_budget"] == 3000
    assert payload["passages"][0]["tag"] == "[1]"
    assert payload["citation_map"]["[1]"]["chunk_id"] == "p1"
    instance = FakeContextAssemblyService.instances[0]
    assert instance.closed is True
    settings = instance.kwargs["settings"]
    assert settings.token_budget == 3000
    assert settings.order_mode == "relevance"
    assert settings.use_parent_child is True


def test_context_cli_plain_output_and_overrides(
    tmp_path: Path,
    capsys: Any,
    monkeypatch: Any,
) -> None:
    patch_pipeline(monkeypatch)
    config = write_config(tmp_path)
    assert (
        context_cli.main(
            [
                "hybrid",
                "search",
                "--config",
                str(config),
                "--token-budget",
                "1200",
                "--order-mode",
                "document_page",
                "--no-parent-child",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "query: hybrid search" in output
    assert "order_mode: document_page" in output
    assert "used_tokens: 10/1200" in output
    assert "[1] (Source: manual.pdf, p.12, \u201cChapter 2 > 2.3 Indexing\u201d)" in output
    assert "citation [1]: chunk_id=p1 doc_id=doc-1 page=12 source=manual.pdf" in output
    settings = FakeContextAssemblyService.instances[0].kwargs["settings"]
    assert settings.token_budget == 1200
    assert settings.order_mode == "document_page"
    assert settings.use_parent_child is False


def test_context_cli_rerank_overrides_are_forwarded(
    tmp_path: Path,
    capsys: Any,
    monkeypatch: Any,
) -> None:
    patch_pipeline(monkeypatch)
    rerank_kwargs: list[dict[str, Any]] = []
    original = FakeRerankingService

    class RecordingRerankingService(original):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            rerank_kwargs.append(kwargs)

    monkeypatch.setattr(context_cli, "RerankingService", RecordingRerankingService)
    config = write_config(tmp_path)
    assert (
        context_cli.main(
            [
                "query",
                "--config",
                str(config),
                "--top-k",
                "8",
                "--disable-reranker",
            ]
        )
        == 0
    )
    capsys.readouterr()
    settings = rerank_kwargs[0]["settings"]
    assert settings.top_k == 8
    assert settings.enabled is False
    assert settings.candidate_limit >= 8


def test_context_cli_bad_config_returns_nonzero(tmp_path: Path, capsys: Any) -> None:
    assert context_cli.main(["query", "--config", str(tmp_path / "missing.yaml")]) == 1
    assert "Config not found" in capsys.readouterr().err
