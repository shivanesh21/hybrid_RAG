from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hybrid_rag import rerank_cli
from hybrid_rag.reranking import RerankHit, RerankResult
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
        dense_rank=1,
        sparse_rank=2,
        fused_score=0.03,
        labels=["keyword", "semantic"],
    )


def make_result(query: str) -> RerankResult:
    return RerankResult(
        query=query,
        results=[
            RerankHit(candidate=make_candidate(), rerank_score=1.25, rank=1),
        ],
        top_k=1,
        candidate_count=1,
        best_score=1.25,
        score_threshold=0.0,
        low_confidence=False,
        reranker="cross_encoder",
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu",
    )


class FakeRetrievalService:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.closed = False

    def __enter__(self) -> FakeRetrievalService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.closed = True

    def retrieve(self, processed: Any) -> RetrievalResult:
        return RetrievalResult(
            query=processed.standalone_query,
            candidates=[make_candidate()],
        )


class FakeRerankingService:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.closed = False
        self.retrieval: RetrievalResult | None = None

    def __enter__(self) -> FakeRerankingService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.closed = True

    def rerank_result(self, retrieval: RetrievalResult) -> RerankResult:
        self.retrieval = retrieval
        return make_result(retrieval.query)


def test_rerank_cli_help_lists_entry_point() -> None:
    help_text = rerank_cli.build_parser().format_help()
    assert "hybrid-rag-rerank" in help_text
    assert "--top-k" in help_text
    assert "--disable-reranker" in help_text


def test_rerank_cli_json_output(tmp_path: Path, capsys: Any, monkeypatch: Any) -> None:
    rerank_instances: list[FakeRerankingService] = []

    def rerank_factory(**kwargs: Any) -> FakeRerankingService:
        service = FakeRerankingService(**kwargs)
        rerank_instances.append(service)
        return service

    monkeypatch.setattr(rerank_cli, "RetrievalService", FakeRetrievalService)
    monkeypatch.setattr(rerank_cli, "RerankingService", rerank_factory)
    config = write_config(tmp_path)
    assert (
        rerank_cli.main(["What", "is", "hybrid", "retrieval?", "--config", str(config), "--json"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["query"] == "What is hybrid retrieval?"
    assert payload["reranker"] == "cross_encoder"
    assert payload["low_confidence"] is False
    assert payload["results"][0]["candidate"]["point_id"] == "p1"
    assert payload["results"][0]["rerank_score"] == 1.25
    settings = rerank_instances[0].kwargs["settings"]
    assert settings.enabled is True
    assert settings.top_k == 6
    assert rerank_instances[0].closed is True


def test_rerank_cli_plain_output_and_overrides(
    tmp_path: Path,
    capsys: Any,
    monkeypatch: Any,
) -> None:
    rerank_instances: list[FakeRerankingService] = []

    def rerank_factory(**kwargs: Any) -> FakeRerankingService:
        service = FakeRerankingService(**kwargs)
        rerank_instances.append(service)
        return service

    monkeypatch.setattr(rerank_cli, "RetrievalService", FakeRetrievalService)
    monkeypatch.setattr(rerank_cli, "RerankingService", rerank_factory)
    config = write_config(tmp_path)
    assert (
        rerank_cli.main(
            [
                "hybrid",
                "search",
                "--config",
                str(config),
                "--top-k",
                "8",
                "--disable-reranker",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "query: hybrid search" in output
    assert "reranker: cross_encoder" in output
    assert "low_confidence: False" in output
    assert "rerank_score=1.250000" in output
    settings = rerank_instances[0].kwargs["settings"]
    assert settings.enabled is False
    assert settings.top_k == 8
    assert settings.candidate_limit >= 8


def test_rerank_cli_bad_config_returns_nonzero(tmp_path: Path, capsys: Any) -> None:
    assert rerank_cli.main(["query", "--config", str(tmp_path / "missing.yaml")]) == 1
    assert "Config not found" in capsys.readouterr().err
