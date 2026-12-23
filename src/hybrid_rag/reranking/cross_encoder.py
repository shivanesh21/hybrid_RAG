"""Cross-encoder re-ranker backed by sentence-transformers."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

from hybrid_rag.embedding.dense import resolve_device
from hybrid_rag.reranking.config import RerankSettings
from hybrid_rag.reranking.interface import DisabledReranker, Reranker
from hybrid_rag.reranking.models import RerankHit, RerankResult
from hybrid_rag.retrieval.models import RetrievalCandidate


def _flatten_scores(raw: Any) -> list[float]:
    scores: list[float] = []

    def _collect(value: Any) -> None:
        if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            for item in value:
                _collect(item)
        else:
            scores.append(float(value))

    _collect(raw)
    return scores


class CrossEncoderReranker:
    """Score ``(query, chunk_text)`` pairs jointly with a cross-encoder.

    The model is selected by device: an explicit ``model_name`` wins, CUDA
    uses ``gpu_model_name`` (BAAI/bge-reranker-base by default) and CPU uses
    ``cpu_model_name`` (MiniLM by default) with chunks truncated to
    ``truncate_tokens`` (512 by default).  The model is loaded lazily and
    warmed once; inference is serialized so repeated async requests are safe.
    """

    _instances: ClassVar[dict[tuple[str, str, int], CrossEncoderReranker]] = {}
    _instances_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        settings: RerankSettings | None = None,
        *,
        model_factory: Callable[[str, str], Any] | None = None,
    ) -> None:
        self.settings = settings or RerankSettings()
        self._model_factory = model_factory
        self._device = resolve_device(self.settings.device)
        self._model_name = self._resolve_model_name()
        self._model: Any | None = None
        self._model_lock = threading.Lock()
        self._warmup_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._warmed_up = False

    @classmethod
    def instance(cls, settings: RerankSettings | None = None) -> CrossEncoderReranker:
        """Return a shared reranker per model/device/truncation tuple."""

        resolved_settings = settings or RerankSettings()
        key = (
            resolved_settings.model_name or "",
            resolved_settings.device,
            resolved_settings.truncate_tokens,
        )
        with cls._instances_lock:
            reranker = cls._instances.get(key)
            if reranker is None:
                reranker = cls(resolved_settings)
                cls._instances[key] = reranker
            return reranker

    def _resolve_model_name(self) -> str:
        if self.settings.model_name:
            return self.settings.model_name
        if self._device != "cpu":
            return self.settings.gpu_model_name
        return self.settings.cpu_model_name

    @property
    def name(self) -> str:
        return "cross_encoder"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        return self._device

    @property
    def is_warmed_up(self) -> bool:
        return self._warmed_up

    @property
    def model(self) -> Any:
        """Load the cross-encoder once per reranker instance."""

        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    model = self._create_model()
                    self._apply_truncation(model)
                    self._model = model
        return self._model

    def _create_model(self) -> Any:
        if self._model_factory is not None:
            return self._model_factory(self.model_name, self.device)
        from sentence_transformers import CrossEncoder

        try:
            model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=self.settings.truncate_tokens,
            )
        except TypeError:
            model = CrossEncoder(self.model_name, device=self.device)
        eval_method = getattr(model, "eval", None)
        if callable(eval_method):
            eval_method()
        return model

    def _apply_truncation(self, model: Any) -> None:
        if hasattr(model, "max_seq_length"):
            with contextlib.suppress(AttributeError, TypeError):
                model.max_seq_length = self.settings.truncate_tokens
        else:
            with contextlib.suppress(AttributeError, TypeError):
                model.max_length = self.settings.truncate_tokens

    def warm_up(self) -> None:
        """Load and score a dummy pair once so the first request is fast."""

        if self._warmed_up:
            return
        with self._warmup_lock:
            if self._warmed_up:
                return
            model = self.model
            with self._inference_lock:
                self._predict(model, [("warm up query", "warm up passage")])
            self._warmed_up = True

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalCandidate],
        *,
        top_k: int | None = None,
    ) -> RerankResult:
        limit = top_k if top_k is not None else self.settings.top_k
        if limit < 1:
            raise ValueError("top_k must be at least 1")
        items = list(candidates)
        if not items:
            return RerankResult(
                query=query,
                results=[],
                top_k=limit,
                candidate_count=0,
                best_score=None,
                score_threshold=self.settings.score_threshold,
                low_confidence=True,
                reranker=self.name,
                model_name=self.model_name,
                device=self.device,
            )

        model = self.model
        pairs = [(query, candidate.text) for candidate in items]
        with self._inference_lock:
            scores = self._predict(model, pairs)
        if len(scores) != len(items):
            raise RuntimeError(
                "Cross-encoder returned an unexpected number of scores: "
                f"{len(scores)} for {len(items)} pairs."
            )

        order = sorted(range(len(items)), key=lambda index: (-scores[index], index))
        selected = order[:limit]
        hits = [
            RerankHit(
                candidate=items[index],
                rerank_score=scores[index],
                rank=rank,
            )
            for rank, index in enumerate(selected, start=1)
        ]
        best_score = hits[0].rerank_score if hits else None
        low_confidence = best_score is None or best_score < self.settings.score_threshold
        return RerankResult(
            query=query,
            results=hits,
            top_k=limit,
            candidate_count=len(items),
            best_score=best_score,
            score_threshold=self.settings.score_threshold,
            low_confidence=low_confidence,
            reranker=self.name,
            model_name=self.model_name,
            device=self.device,
        )

    def _predict(self, model: Any, pairs: list[tuple[str, str]]) -> list[float]:
        raw = model.predict(
            pairs,
            batch_size=self.settings.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return _flatten_scores(raw)


def build_reranker(settings: RerankSettings | None = None) -> Reranker:
    """Create the configured reranker, or the disabled pass-through."""

    resolved = settings or RerankSettings()
    if not resolved.enabled:
        return DisabledReranker(resolved)
    return CrossEncoderReranker(resolved)


__all__ = ["CrossEncoderReranker", "DisabledReranker", "Reranker", "build_reranker"]
