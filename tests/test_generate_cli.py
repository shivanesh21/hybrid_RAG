from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

from hybrid_rag import generate_cli
from hybrid_rag.context.models import AssembledContext, CitationEntry, ContextPassage
from hybrid_rag.generation import (
    ChatMessage,
    DoneEvent,
    GenerationResult,
    SourceCard,
    TokenEvent,
    TokenUsage,
    format_sse_event,
)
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
    instances: ClassVar[list[FakeRerankingService]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        FakeRerankingService.instances.append(self)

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
        FakeContextAssemblyService.instances.append(self)

    def __enter__(self) -> FakeContextAssemblyService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        pass

    def assemble_reranked(self, reranked: RerankResult) -> AssembledContext:
        return make_assembled(reranked.query)


class FakeGenerationService:
    instances: ClassVar[list[FakeGenerationService]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.generate_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.sse_calls: list[dict[str, Any]] = []
        self.closed = False
        FakeGenerationService.instances.append(self)

    def __enter__(self) -> FakeGenerationService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.closed = True

    def _result(self, question: str) -> GenerationResult:
        return GenerationResult(
            request_id="req-1",
            question=question,
            answer="Grounded answer [1].",
            raw_answer="Grounded answer [1].",
            citations=[
                SourceCard(
                    tag="[1]",
                    chunk_id="p1",
                    doc_id="doc-1",
                    page=12,
                    source_filename="manual.pdf",
                    heading="Chapter 2 > 2.3 Indexing",
                    snippet="Hybrid retrieval combines dense and sparse search.",
                )
            ],
            model="gpt-4o-mini",
            attempts=1,
            usage=TokenUsage(
                prompt_tokens=40,
                completion_tokens=5,
                total_tokens=45,
            ),
            latency_ms=12.5,
        )

    def generate(
        self,
        question: str,
        context: AssembledContext,
        *,
        history: tuple[ChatMessage, ...] = (),
    ) -> GenerationResult:
        self.generate_calls.append(
            {"question": question, "context": context, "history": list(history)}
        )
        return self._result(question)

    def stream(
        self,
        question: str,
        context: AssembledContext,
        *,
        history: tuple[ChatMessage, ...] = (),
    ) -> Any:
        self.stream_calls.append(
            {"question": question, "context": context, "history": list(history)}
        )
        result = self._result(question)
        yield TokenEvent(text="Grounded ")
        yield TokenEvent(text="answer [1].")
        yield DoneEvent(result=result)

    def stream_sse(
        self,
        question: str,
        context: AssembledContext,
        *,
        history: tuple[ChatMessage, ...] = (),
    ) -> Any:
        self.sse_calls.append({"question": question, "context": context, "history": list(history)})
        result = self._result(question)
        yield format_sse_event("token", {"text": "Grounded "})
        yield format_sse_event("token", {"text": "answer [1]."})
        yield format_sse_event("done", result.model_dump(mode="json"))


def patch_pipeline(monkeypatch: Any) -> None:
    FakeGenerationService.instances = []
    FakeRerankingService.instances = []
    FakeContextAssemblyService.instances = []
    monkeypatch.setattr(generate_cli, "QueryProcessor", FakeQueryProcessor)
    monkeypatch.setattr(generate_cli, "RetrievalService", FakeRetrievalService)
    monkeypatch.setattr(generate_cli, "RerankingService", FakeRerankingService)
    monkeypatch.setattr(generate_cli, "ContextAssemblyService", FakeContextAssemblyService)
    monkeypatch.setattr(generate_cli, "GenerationService", FakeGenerationService)


def test_generate_cli_help_lists_entry_point() -> None:
    help_text = generate_cli.build_parser().format_help()
    assert "hybrid-rag-generate" in help_text
    assert "--sse" in help_text
    assert "--history-file" in help_text
    assert "--json" in help_text


def test_generate_cli_default_streams_answer_and_sources(
    tmp_path: Path,
    capsys: Any,
    monkeypatch: Any,
) -> None:
    patch_pipeline(monkeypatch)
    config = write_config(tmp_path)
    assert generate_cli.main(["What", "is", "hybrid", "retrieval?", "--config", str(config)]) == 0
    output = capsys.readouterr().out
    assert "Grounded answer [1]." in output
    assert "Sources:" in output
    assert "[1] manual.pdf, p.12, Chapter 2 > 2.3 Indexing" in output
    assert "(doc_id=doc-1, chunk_id=p1)" in output
    instance = FakeGenerationService.instances[0]
    assert instance.closed is True
    assert instance.stream_calls[0]["question"] == "What is hybrid retrieval?"
    assert instance.generate_calls == []
    assert instance.stream_calls[0]["history"] == []
    settings = instance.kwargs["settings"]
    assert settings.temperature == 0.1
    assert settings.primary_model == "gpt-4o-mini"


def test_generate_cli_json_output(tmp_path: Path, capsys: Any, monkeypatch: Any) -> None:
    patch_pipeline(monkeypatch)
    config = write_config(tmp_path)
    assert (
        generate_cli.main(["What", "is", "hybrid", "retrieval?", "--config", str(config), "--json"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["question"] == "What is hybrid retrieval?"
    assert payload["answer"] == "Grounded answer [1]."
    assert payload["citations"][0]["chunk_id"] == "p1"
    assert payload["usage"]["total_tokens"] == 45
    instance = FakeGenerationService.instances[0]
    assert instance.generate_calls
    assert instance.stream_calls == []


def test_generate_cli_sse_output(tmp_path: Path, capsys: Any, monkeypatch: Any) -> None:
    patch_pipeline(monkeypatch)
    config = write_config(tmp_path)
    assert generate_cli.main(["hybrid", "search", "--config", str(config), "--sse"]) == 0
    output = capsys.readouterr().out
    assert 'event: token\ndata: {"text":"Grounded "}\n\n' in output
    assert "event: done\ndata: " in output
    assert '"answer":"Grounded answer [1]."' in output
    instance = FakeGenerationService.instances[0]
    assert instance.sse_calls
    assert instance.generate_calls == []
    assert instance.stream_calls == []


def test_generate_cli_overrides_and_history_file(
    tmp_path: Path,
    capsys: Any,
    monkeypatch: Any,
) -> None:
    patch_pipeline(monkeypatch)
    config = write_config(tmp_path)
    history_path = tmp_path / "history.json"
    history_path.write_text(
        json.dumps(
            [
                {"role": "user", "content": "earlier question"},
                {"role": "assistant", "content": "earlier answer"},
            ]
        ),
        encoding="utf-8",
    )
    assert (
        generate_cli.main(
            [
                "follow",
                "up",
                "--config",
                str(config),
                "--history-file",
                str(history_path),
                "--token-budget",
                "1500",
                "--order-mode",
                "document_page",
                "--no-parent-child",
                "--top-k",
                "8",
                "--disable-reranker",
            ]
        )
        == 0
    )
    capsys.readouterr()
    context_settings = FakeContextAssemblyService.instances[0].kwargs["settings"]
    assert context_settings.token_budget == 1500
    assert context_settings.order_mode == "document_page"
    assert context_settings.use_parent_child is False
    rerank_settings = FakeRerankingService.instances[0].kwargs["settings"]
    assert rerank_settings.top_k == 8
    assert rerank_settings.enabled is False
    assert rerank_settings.candidate_limit >= 8
    generation_instance = FakeGenerationService.instances[0]
    history = generation_instance.stream_calls[0]["history"]
    assert [message.content for message in history] == [
        "earlier question",
        "earlier answer",
    ]
    assert generation_instance.stream_calls[0]["question"] == "follow up"


def test_generate_cli_bad_config_and_missing_history_errors(
    tmp_path: Path,
    capsys: Any,
) -> None:
    assert generate_cli.main(["query", "--config", str(tmp_path / "missing.yaml")]) == 1
    assert "Config not found" in capsys.readouterr().err

    config = write_config(tmp_path)
    assert (
        generate_cli.main(
            [
                "query",
                "--config",
                str(config),
                "--history-file",
                str(tmp_path / "missing.json"),
            ]
        )
        == 1
    )
    assert "error:" in capsys.readouterr().err


def test_generate_cli_reports_sse_error_frame_as_nonzero(
    tmp_path: Path,
    capsys: Any,
    monkeypatch: Any,
) -> None:
    patch_pipeline(monkeypatch)

    class FailingSSEService(FakeGenerationService):
        def stream_sse(
            self,
            question: str,
            context: AssembledContext,
            *,
            history: tuple[ChatMessage, ...] = (),
        ) -> Any:
            yield format_sse_event("error", {"error": "provider down"})

    monkeypatch.setattr(generate_cli, "GenerationService", FailingSSEService)
    config = write_config(tmp_path)
    assert generate_cli.main(["query", "--config", str(config), "--sse"]) == 1
    output = capsys.readouterr().out
    assert "event: error" in output
    assert "provider down" in output
