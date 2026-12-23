from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from hybrid_rag.reranking import (
    DEFAULT_CPU_MODEL,
    DEFAULT_GPU_MODEL,
    CrossEncoderReranker,
    DisabledReranker,
    Reranker,
    RerankingService,
    RerankResult,
    RerankSettings,
    build_reranker,
    load_rerank_settings,
)
from hybrid_rag.retrieval import RetrievalCandidate, RetrievalResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeCrossEncoder:
    def __init__(
        self,
        *,
        scores: dict[str, float] | None = None,
        fail_count: int | None = None,
    ) -> None:
        self.scores = scores or {}
        self.fail_count = fail_count
        self.predict_calls: list[dict[str, Any]] = []
        self.max_length: int | None = None

    def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> list[float]:
        self.predict_calls.append({"pairs": list(pairs), "kwargs": kwargs})
        if self.fail_count is not None:
            return [1.0] * (len(pairs) + self.fail_count)
        values: list[float] = []
        for _query, text in pairs:
            if text in self.scores:
                values.append(self.scores[text])
            elif text == "warm up passage":
                values.append(-1.0)
            else:
                values.append(0.0)
        return values


def make_candidate(
    index: int,
    *,
    text: str | None = None,
    doc_id: str = "doc",
    fused_score: float | None = None,
) -> RetrievalCandidate:
    return RetrievalCandidate(
        point_id=f"p{index}",
        text=text if text is not None else f"chunk text {index}",
        doc_id=doc_id,
        doc_title="Manual",
        dense_rank=index + 1,
        sparse_rank=index + 1,
        fused_score=float(index) if fused_score is None else fused_score,
        labels=["keyword", "semantic"],
    )


def test_rerank_defaults_match_module6_requirements() -> None:
    settings = RerankSettings()
    assert settings.enabled is True
    assert settings.candidate_limit == 30
    assert settings.top_k == 6
    assert 5 <= settings.top_k <= 8
    assert settings.device == "auto"
    assert settings.cpu_model_name == DEFAULT_CPU_MODEL
    assert settings.gpu_model_name == DEFAULT_GPU_MODEL
    assert settings.truncate_tokens == 512
    assert settings.batch_size == 16
    assert settings.score_threshold == 0.0
    assert settings.warm_up_on_start is True


def test_load_project_config_reranking_section() -> None:
    settings = load_rerank_settings(PROJECT_ROOT / "config.yaml")
    assert settings.enabled is True
    assert settings.candidate_limit == 30
    assert settings.top_k == 6
    assert settings.truncate_tokens == 512
    assert settings.score_threshold == 0.0


def test_load_rerank_settings_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "reranking:\n"
        "  enabled: false\n"
        "  candidate_limit: 20\n"
        "  top_k: 5\n"
        "  device: cpu\n"
        "  score_threshold: 0.4\n"
        "  batch_size: 8\n",
        encoding="utf-8",
    )
    settings = load_rerank_settings(path)
    assert settings.enabled is False
    assert settings.candidate_limit == 20
    assert settings.top_k == 5
    assert settings.device == "cpu"
    assert settings.score_threshold == 0.4
    assert settings.batch_size == 8


def test_environment_overrides_yaml(tmp_path: Path, monkeypatch: Any) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("reranking:\n  top_k: 5\n  batch_size: 8\n", encoding="utf-8")
    monkeypatch.setenv("HYBRID_RAG_RERANK_TOP_K", "8")
    monkeypatch.setenv("HYBRID_RAG_RERANK_BATCH_SIZE", "4")
    settings = load_rerank_settings(path)
    assert settings.top_k == 8
    assert settings.batch_size == 4


def test_invalid_rerank_settings_are_rejected() -> None:
    with pytest.raises(ValidationError):
        RerankSettings(top_k=0)
    with pytest.raises(ValidationError):
        RerankSettings(candidate_limit=5, top_k=8)
    with pytest.raises(ValidationError):
        RerankSettings(truncate_tokens=16)
    with pytest.raises(ValidationError):
        RerankSettings(batch_size=0)


def test_cross_encoder_selects_models_by_device_and_truncates_to_512() -> None:
    calls: list[tuple[str, str]] = []

    def factory(model_name: str, device: str) -> FakeCrossEncoder:
        calls.append((model_name, device))
        return FakeCrossEncoder()

    cpu_settings = RerankSettings(device="cpu")
    cpu = CrossEncoderReranker(cpu_settings, model_factory=factory)
    assert cpu.device == "cpu"
    assert cpu.model_name == DEFAULT_CPU_MODEL
    assert cpu.name == "cross_encoder"
    model = cpu.model
    assert isinstance(model, FakeCrossEncoder)
    assert model.max_length == 512
    assert calls == [(DEFAULT_CPU_MODEL, "cpu")]

    gpu_settings = RerankSettings(device="cuda")
    gpu = CrossEncoderReranker(gpu_settings, model_factory=factory)
    assert gpu.device == "cuda"
    assert gpu.model_name == DEFAULT_GPU_MODEL
    assert gpu.model is not None
    assert calls[-1] == (DEFAULT_GPU_MODEL, "cuda")

    explicit_settings = RerankSettings(device="cpu", model_name="custom/reranker")
    explicit = CrossEncoderReranker(explicit_settings, model_factory=factory)
    assert explicit.model_name == "custom/reranker"


def test_cross_encoder_warm_up_loads_and_predicts_once() -> None:
    factory_calls: list[tuple[str, str]] = []
    fake_model = FakeCrossEncoder()

    def factory(model_name: str, device: str) -> FakeCrossEncoder:
        factory_calls.append((model_name, device))
        return fake_model

    reranker = CrossEncoderReranker(
        RerankSettings(device="cpu"),
        model_factory=factory,
    )
    assert reranker.is_warmed_up is False
    reranker.warm_up()
    assert reranker.is_warmed_up is True
    assert len(factory_calls) == 1
    assert len(fake_model.predict_calls) == 1
    assert fake_model.predict_calls[0]["pairs"] == [("warm up query", "warm up passage")]

    reranker.warm_up()
    assert len(fake_model.predict_calls) == 1

    reranker.rerank("q", [make_candidate(0)])
    assert len(fake_model.predict_calls) == 2
    assert len(factory_calls) == 1


def test_cross_encoder_scores_sorts_and_keeps_top_k() -> None:
    fake_model = FakeCrossEncoder(
        scores={
            "chunk text 0": 0.2,
            "chunk text 1": -1.5,
            "chunk text 2": 2.5,
            "chunk text 3": 0.2,
        }
    )
    settings = RerankSettings(
        device="cpu",
        top_k=3,
        batch_size=8,
        score_threshold=0.0,
    )
    reranker = CrossEncoderReranker(
        settings,
        model_factory=lambda model_name, device: fake_model,
    )
    candidates = [make_candidate(index) for index in range(4)]

    result = reranker.rerank("query", candidates)

    assert result.reranker == "cross_encoder"
    assert result.query == "query"
    assert result.top_k == 3
    assert result.candidate_count == 4
    assert [hit.candidate.point_id for hit in result.results] == ["p2", "p0", "p3"]
    assert [hit.rank for hit in result.results] == [1, 2, 3]
    assert [hit.rerank_score for hit in result.results] == [2.5, 0.2, 0.2]
    assert result.best_score == 2.5
    assert result.low_confidence is False
    assert result.warnings == []

    call = fake_model.predict_calls[0]
    assert call["pairs"] == [("query", f"chunk text {index}") for index in range(4)]
    assert call["kwargs"]["batch_size"] == 8
    assert call["kwargs"]["show_progress_bar"] is False
    assert call["kwargs"]["convert_to_numpy"] is True


def test_cross_encoder_top_k_override_and_threshold_abstention() -> None:
    fake_model = FakeCrossEncoder(
        scores={"chunk text 0": 0.25, "chunk text 1": 0.1, "chunk text 2": 0.3}
    )
    reranker = CrossEncoderReranker(
        RerankSettings(device="cpu", top_k=2, score_threshold=0.5),
        model_factory=lambda model_name, device: fake_model,
    )
    result = reranker.rerank("query", [make_candidate(index) for index in range(3)])
    assert len(result.results) == 2
    assert result.best_score == 0.3
    assert result.score_threshold == 0.5
    assert result.low_confidence is True

    high = reranker.rerank(
        "query",
        [make_candidate(index) for index in range(3)],
        top_k=1,
    )
    assert high.top_k == 1
    assert len(high.results) == 1
    assert high.low_confidence is True


def test_cross_encoder_empty_candidates_and_errors() -> None:
    fake_model = FakeCrossEncoder()
    reranker = CrossEncoderReranker(
        RerankSettings(device="cpu"),
        model_factory=lambda model_name, device: fake_model,
    )
    empty = reranker.rerank("query", [])
    assert empty.results == []
    assert empty.candidate_count == 0
    assert empty.best_score is None
    assert empty.low_confidence is True
    assert fake_model.predict_calls == []

    with pytest.raises(ValueError, match="top_k"):
        reranker.rerank("query", [make_candidate(0)], top_k=0)

    broken = CrossEncoderReranker(
        RerankSettings(device="cpu"),
        model_factory=lambda model_name, device: FakeCrossEncoder(fail_count=1),
    )
    with pytest.raises(RuntimeError, match="unexpected number of scores"):
        broken.rerank("query", [make_candidate(0), make_candidate(1)])


def test_disabled_reranker_preserves_fused_order() -> None:
    settings = RerankSettings(top_k=2, score_threshold=99.0)
    reranker = DisabledReranker(settings)
    assert isinstance(reranker, Reranker)
    assert reranker.name == "disabled"
    assert reranker.model_name is None
    assert reranker.device is None
    candidates = [make_candidate(index, fused_score=1.0 - index * 0.1) for index in range(4)]

    result = reranker.rerank("query", candidates)

    assert [hit.candidate.point_id for hit in result.results] == ["p0", "p1"]
    assert [hit.rerank_score for hit in result.results] == [pytest.approx(1.0), pytest.approx(0.9)]
    assert result.low_confidence is False
    assert result.warnings
    assert "disabled" in result.warnings[0]

    empty = DisabledReranker(settings).rerank("query", [])
    assert empty.low_confidence is True
    assert empty.best_score is None


def test_build_reranker_respects_enabled_flag() -> None:
    disabled = build_reranker(RerankSettings(enabled=False))
    assert isinstance(disabled, DisabledReranker)
    enabled = build_reranker(RerankSettings(enabled=True, device="cpu"))
    assert isinstance(enabled, CrossEncoderReranker)


class FakeReranker:
    def __init__(self, *, delay: float = 0.0) -> None:
        self.delay = delay
        self.warm_up_calls = 0
        self.calls: list[tuple[str, list[RetrievalCandidate], int | None]] = []
        self.thread_names: list[str] = []

    @property
    def name(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str | None:
        return "fake/model"

    @property
    def device(self) -> str | None:
        return "cpu"

    def warm_up(self) -> None:
        self.warm_up_calls += 1

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalCandidate],
        *,
        top_k: int | None = None,
    ) -> RerankResult:
        self.thread_names.append(threading.current_thread().name)
        if self.delay:
            time.sleep(self.delay)
        items = list(candidates)
        self.calls.append((query, items, top_k))
        limit = top_k if top_k is not None else 1
        selected = list(reversed(items))[:limit]
        from hybrid_rag.reranking.models import RerankHit

        hits = [
            RerankHit(candidate=candidate, rerank_score=0.9 - index * 0.1, rank=index + 1)
            for index, candidate in enumerate(selected)
        ]
        return RerankResult(
            query=query,
            results=hits,
            top_k=limit,
            candidate_count=len(items),
            best_score=hits[0].rerank_score if hits else None,
            score_threshold=0.0,
            low_confidence=not hits,
            reranker=self.name,
            model_name=self.model_name,
            device=self.device,
        )


def test_service_warms_up_and_limits_candidates_and_top_k() -> None:
    fake = FakeReranker()
    settings = RerankSettings(
        candidate_limit=5,
        top_k=3,
        warm_up_on_start=True,
    )
    service = RerankingService(settings, reranker=fake)
    assert fake.warm_up_calls == 1

    candidates = [make_candidate(index) for index in range(10)]
    result = service.rerank("query", candidates)

    assert fake.calls[0][0] == "query"
    assert [c.point_id for c in fake.calls[0][1]] == ["p0", "p1", "p2", "p3", "p4"]
    assert fake.calls[0][2] == 3
    assert result.top_k == 3
    assert [hit.candidate.point_id for hit in result.results] == ["p4", "p3", "p2"]
    service.close()
    service.close()

    fake2 = FakeReranker()
    RerankingService(settings, reranker=fake2, warm_up=False)
    assert fake2.warm_up_calls == 0


def test_service_rerank_result_uses_retrieval_query() -> None:
    fake = FakeReranker()
    service = RerankingService(
        RerankSettings(candidate_limit=30, top_k=2, warm_up_on_start=False),
        reranker=fake,
    )
    retrieval = RetrievalResult(
        query="retrieval query",
        candidates=[make_candidate(index) for index in range(4)],
    )
    result = service.rerank_result(retrieval)
    assert result.query == "retrieval query"
    assert fake.calls[0][0] == "retrieval query"
    assert [hit.candidate.point_id for hit in result.results] == ["p3", "p2"]
    service.warm_up()
    assert fake.warm_up_calls == 1
    service.close()


def test_service_rerank_async_runs_in_thread_pool_without_blocking_event_loop() -> None:
    fake = FakeReranker(delay=0.05)
    settings = RerankSettings(candidate_limit=30, top_k=2, warm_up_on_start=False)
    service = RerankingService(settings, reranker=fake)

    async def scenario() -> tuple[RerankResult, int]:
        ticks = 0

        async def ticker() -> None:
            nonlocal ticks
            for _ in range(5):
                await asyncio.sleep(0.005)
                ticks += 1

        task = asyncio.create_task(ticker())
        result = await service.rerank_async(
            "async query",
            [make_candidate(index) for index in range(4)],
        )
        await task
        return result, ticks

    try:
        result, ticks = asyncio.run(scenario())
    finally:
        service.close()

    assert result.query == "async query"
    assert [hit.candidate.point_id for hit in result.results] == ["p3", "p2"]
    assert ticks >= 1
    assert fake.thread_names
    assert fake.thread_names[0].startswith("hybrid-rag-rerank")

    async def result_scenario() -> RerankResult:
        service2 = RerankingService(settings, reranker=FakeReranker(), warm_up=False)
        try:
            return await service2.rerank_result_async(
                RetrievalResult(
                    query="result query",
                    candidates=[make_candidate(0), make_candidate(1)],
                )
            )
        finally:
            service2.close()

    async_result = asyncio.run(result_scenario())
    assert async_result.query == "result query"
    assert [hit.candidate.point_id for hit in async_result.results] == ["p1", "p0"]
