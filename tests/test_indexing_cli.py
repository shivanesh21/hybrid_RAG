from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hybrid_rag import index_cli
from hybrid_rag.indexing import IndexOutcome, Job, JobState


def make_outcome() -> IndexOutcome:
    now = datetime.now(UTC)
    job = Job(
        job_id="job-1",
        doc_id="doc-1",
        source="manual.txt",
        state=JobState.DONE,
        created_at=now,
        updated_at=now,
        started_at=now,
        finished_at=now,
    )
    return IndexOutcome(
        status="indexed",
        job=job,
        doc_id="doc-1",
        sha256="a" * 64,
        chunk_count=3,
        indexed_count=3,
        deleted_existing=False,
    )


class FakeService:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    def __enter__(self) -> FakeService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.closed = True

    def index_source(self, source: str, **kwargs: Any) -> IndexOutcome:
        self.calls.append((source, kwargs))
        return make_outcome()


def install_fake_service(monkeypatch: Any) -> list[FakeService]:
    instances: list[FakeService] = []

    def factory(**kwargs: Any) -> FakeService:
        service = FakeService(**kwargs)
        instances.append(service)
        return service

    monkeypatch.setattr(index_cli, "IndexingService", factory)
    return instances


def test_index_cli_json_output(tmp_path: Path, capsys: Any, monkeypatch: Any) -> None:
    source = tmp_path / "manual.txt"
    source.write_text("Hybrid retrieval content.", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("chunking:\n  chunk_size: 100\n", encoding="utf-8")
    instances = install_fake_service(monkeypatch)

    assert (
        index_cli.main(
            [
                str(source),
                "--config",
                str(config),
                "--tag",
                "rag",
                "--tag",
                "hybrid",
                "--memory",
                "--json",
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "indexed"
    assert payload["job"]["job_id"] == "job-1"
    assert payload["doc_id"] == "doc-1"
    assert payload["chunk_count"] == 3
    assert instances[0].calls[0][1]["tags"] == ["rag", "hybrid"]
    assert instances[0].calls[0][1]["deduplicate"] is False
    assert instances[0].closed is True


def test_index_cli_plain_output(tmp_path: Path, capsys: Any, monkeypatch: Any) -> None:
    source = tmp_path / "manual.txt"
    source.write_text("Hybrid retrieval content.", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("", encoding="utf-8")
    install_fake_service(monkeypatch)

    assert index_cli.main([str(source), "--config", str(config)]) == 0

    output = capsys.readouterr().out
    assert "status: indexed" in output
    assert "job_id: job-1" in output
    assert "doc_id: doc-1" in output
    assert "chunks: 3" in output
    assert "indexed: 3" in output
    assert "deleted_existing: False" in output


def test_index_cli_bad_config_returns_nonzero(
    tmp_path: Path,
    capsys: Any,
    monkeypatch: Any,
) -> None:
    source = tmp_path / "manual.txt"
    source.write_text("Body.", encoding="utf-8")
    install_fake_service(monkeypatch)

    assert index_cli.main([str(source), "--config", str(tmp_path / "missing.yaml")]) == 1
    assert "Config not found" in capsys.readouterr().err


def test_index_cli_service_error_returns_nonzero(
    tmp_path: Path,
    capsys: Any,
    monkeypatch: Any,
) -> None:
    source = tmp_path / "manual.txt"
    source.write_text("Body.", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("", encoding="utf-8")

    class FailingService(FakeService):
        def index_source(self, source: str, **kwargs: Any) -> IndexOutcome:
            raise RuntimeError("qdrant unavailable")

    instances: list[FailingService] = []

    def factory(**kwargs: Any) -> FailingService:
        service = FailingService(**kwargs)
        instances.append(service)
        return service

    monkeypatch.setattr(index_cli, "IndexingService", factory)

    assert index_cli.main([str(source), "--config", str(config)]) == 1
    assert "qdrant unavailable" in capsys.readouterr().err
    assert instances[0].closed is True
