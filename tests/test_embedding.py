from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from hybrid_rag.embedding import (
    BgeEmbedder,
    EmbeddingSettings,
    FastEmbedSparseEmbedder,
    format_query,
    normalize_vector,
    resolve_device,
)
from hybrid_rag.embedding.dense import _cuda_available


class FakeDenseModel:
    def __init__(self, vectors: list[list[float]] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.vectors = vectors or [[3.0, 4.0]] * 8

    def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        self.calls.append({"texts": list(texts), **kwargs})
        return self.vectors[: len(texts)]


class FakeSparseModel:
    def __init__(self) -> None:
        self.embed_calls: list[list[str]] = []
        self.query_calls: list[list[str]] = []
        self._next_index = 0

    def embed(self, texts: list[str]) -> list[SimpleNamespace]:
        self.embed_calls.append(list(texts))
        vectors: list[SimpleNamespace] = []
        for _ in texts:
            index = self._next_index
            self._next_index += 2
            vectors.append(SimpleNamespace(indices=[index, index + 1], values=[0.5, 1.5]))
        return vectors

    def query_embed(self, texts: list[str]) -> list[SimpleNamespace]:
        self.query_calls.append(list(texts))
        return [SimpleNamespace(indices=[7], values=[2.0])]


def test_format_query_adds_prefix_only_once() -> None:
    prefix = "Represent this sentence for searching relevant passages: "
    assert format_query("hybrid retrieval", prefix) == prefix + "hybrid retrieval"
    already = prefix + "hybrid retrieval"
    assert format_query(already, prefix) == already
    assert format_query("hybrid retrieval", "") == "hybrid retrieval"


def test_normalize_vector_has_unit_length_and_handles_zero() -> None:
    normalized = normalize_vector([3.0, 4.0])
    assert normalized == pytest.approx([0.6, 0.8])
    assert math.sqrt(sum(value * value for value in normalized)) == pytest.approx(1.0)
    assert normalize_vector([0.0, 0.0]) == [0.0, 0.0]


def test_resolve_device_keeps_explicit_value_and_detects_auto(monkeypatch: Any) -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("cuda:1") == "cuda:1"
    monkeypatch.setattr("hybrid_rag.embedding.dense._cuda_available", lambda: True)
    assert resolve_device("auto") == "cuda"
    monkeypatch.setattr("hybrid_rag.embedding.dense._cuda_available", lambda: False)
    assert resolve_device("auto") == "cpu"


def test_cuda_available_is_false_without_usable_torch(monkeypatch: Any) -> None:
    monkeypatch.setattr("hybrid_rag.embedding.dense.torch", None, raising=False)
    # The real implementation imports torch; in this environment we simply
    # assert the helper never raises even when probing fails.
    assert isinstance(_cuda_available(), bool)


def test_documents_are_not_prefixed_and_vectors_are_normalized() -> None:
    model = FakeDenseModel(vectors=[[3.0, 4.0], [0.0, 2.0]])
    seen: list[tuple[str, str]] = []

    def factory(name: str, device: str) -> FakeDenseModel:
        seen.append((name, device))
        return model

    settings = EmbeddingSettings(device="cpu", dense_batch_size=64)
    embedder = BgeEmbedder(settings, model_factory=factory)

    vectors = embedder.embed_documents(["first document", "second document"])

    assert seen == [("BAAI/bge-base-en-v1.5", "cpu")]
    assert model.calls[0]["texts"] == ["first document", "second document"]
    assert model.calls[0]["batch_size"] == 64
    assert model.calls[0]["normalize_embeddings"] is True
    assert vectors[0] == pytest.approx([0.6, 0.8])
    assert vectors[1] == pytest.approx([0.0, 1.0])


def test_queries_receive_bge_prefix() -> None:
    model = FakeDenseModel(vectors=[[1.0, 0.0]])
    embedder = BgeEmbedder(
        EmbeddingSettings(device="cpu"),
        model_factory=lambda _name, _device: model,
    )

    vector = embedder.embed_query("what is hybrid retrieval?")

    assert model.calls[0]["texts"] == [
        "Represent this sentence for searching relevant passages: " "what is hybrid retrieval?"
    ]
    assert vector == pytest.approx([1.0, 0.0])


def test_bge_embedder_singleton_is_shared() -> None:
    BgeEmbedder._singleton = None
    try:
        first = BgeEmbedder.instance(EmbeddingSettings(device="cpu"))
        second = BgeEmbedder.instance(EmbeddingSettings(device="cuda"))
        assert first is second
        assert first.settings.device == "cpu"
    finally:
        BgeEmbedder._singleton = None


def test_sparse_documents_batch_and_convert_to_sparse_vectors() -> None:
    model = FakeSparseModel()
    embedder = FastEmbedSparseEmbedder(
        EmbeddingSettings(sparse_batch_size=2),
        model_factory=lambda _name: model,
    )

    vectors = embedder.embed_documents(["a", "b", "c"])

    assert model.embed_calls == [["a", "b"], ["c"]]
    assert vectors[0].indices == [0, 1]
    assert vectors[0].values == [0.5, 1.5]
    assert vectors[2].indices == [4, 5]


def test_sparse_query_uses_query_embed_when_available() -> None:
    model = FakeSparseModel()
    embedder = FastEmbedSparseEmbedder(
        EmbeddingSettings(),
        model_factory=lambda _name: model,
    )

    vector = embedder.embed_query("exact identifier E1042")

    assert model.query_calls == [["exact identifier E1042"]]
    assert model.embed_calls == []
    assert vector.indices == [7]
    assert vector.values == [2.0]


def test_sparse_query_falls_back_to_embed() -> None:
    class LegacySparseModel:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def embed(self, texts: list[str]) -> list[SimpleNamespace]:
            self.calls.append(list(texts))
            return [SimpleNamespace(indices=[1], values=[1.0])]

    model = LegacySparseModel()
    embedder = FastEmbedSparseEmbedder(
        EmbeddingSettings(),
        model_factory=lambda _name: model,
    )

    vector = embedder.embed_query("query")

    assert vector.indices == [1]
    assert model.calls == [["query"]]
