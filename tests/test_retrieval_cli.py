from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hybrid_rag import retrieve_cli
from hybrid_rag.query import ProcessedQuery
from hybrid_rag.retrieval import RetrievalCandidate, RetrievalResult


def write_config(tmp_path: Path, content: str = "") -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def make_result(query: str) -> RetrievalResult:
    return RetrievalResult(
        query=query,
        candidates=[
            RetrievalCandidate(
                point_id="p1",
                text="Hybrid retrieval combines dense and sparse search.",
                doc_id="doc-1",
                doc_title="Manual",
                dense_rank=1,
                sparse_rank=2,
                dense_score=0.9,
                sparse_score=7.5,
                fused_score=0.03,
                labels=["keyword", "semantic"],
            )
        ],
        dense_count=1,
        sparse_count=1,
        fusion_method="rrf",
        rrf_k=60,
        fusion_top_n=30,
        server_side_fusion=True,
    )


class FakeRetrievalService:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.processed: ProcessedQuery | None = None
        self.closed = False

    def __enter__(self) -> FakeRetrievalService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.closed = True

    def retrieve(self, processed: ProcessedQuery) -> RetrievalResult:
        self.processed = processed
        return make_result(processed.standalone_query)


def test_retrieve_cli_help_lists_entry_point() -> None:
    help_text = retrieve_cli.build_parser().format_help()
    assert "hybrid-rag-retrieve" in help_text
    assert "--fusion-method" in help_text
    assert "--json" in help_text


def test_retrieve_cli_json_output(tmp_path: Path, capsys: Any, monkeypatch: Any) -> None:
    instances: list[FakeRetrievalService] = []

    def factory(**kwargs: Any) -> FakeRetrievalService:
        service = FakeRetrievalService(**kwargs)
        instances.append(service)
        return service

    monkeypatch.setattr(retrieve_cli, "RetrievalService", factory)
    config = write_config(tmp_path)
    assert (
        retrieve_cli.main(
            [
                "What",
                "is",
                "hybrid",
                "retrieval?",
                "--config",
                str(config),
                "--tag",
                "rag",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["query"] == "What is hybrid retrieval?"
    assert payload["server_side_fusion"] is True
    assert payload["candidates"][0]["point_id"] == "p1"
    assert payload["candidates"][0]["match_label"] == "keyword + semantic"
    assert payload["candidates"][0]["dense_rank"] == 1
    assert payload["candidates"][0]["sparse_rank"] == 2
    assert instances[0].processed is not None
    assert instances[0].processed.filters.tags == ["rag"]
    assert instances[0].closed is True


def test_retrieve_cli_plain_output_and_overrides(
    tmp_path: Path,
    capsys: Any,
    monkeypatch: Any,
) -> None:
    instances: list[FakeRetrievalService] = []

    def factory(**kwargs: Any) -> FakeRetrievalService:
        service = FakeRetrievalService(**kwargs)
        instances.append(service)
        return service

    monkeypatch.setattr(retrieve_cli, "RetrievalService", factory)
    config = write_config(tmp_path)
    assert (
        retrieve_cli.main(
            [
                "hybrid",
                "search",
                "--config",
                str(config),
                "--fusion-method",
                "weighted_rrf",
                "--dense-top-k",
                "20",
                "--sparse-top-k",
                "25",
                "--fusion-top-n",
                "10",
                "--rrf-k",
                "30",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "query: hybrid search" in output
    assert "fusion_method: rrf" in output
    assert "candidates: 1" in output
    assert "label=keyword + semantic" in output
    assert "dense_rank=1" in output
    assert "sparse_rank=2" in output
    settings = instances[0].kwargs["settings"]
    assert settings.fusion_method == "weighted_rrf"
    assert settings.dense_top_k == 20
    assert settings.sparse_top_k == 25
    assert settings.fusion_top_n == 10
    assert settings.rrf_k == 30


def test_retrieve_cli_bad_config_returns_nonzero(tmp_path: Path, capsys: Any) -> None:
    assert retrieve_cli.main(["query", "--config", str(tmp_path / "missing.yaml")]) == 1
    assert "Config not found" in capsys.readouterr().err
