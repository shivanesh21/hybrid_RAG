from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from hybrid_rag.api import APIContainer, APISettings, create_app
from hybrid_rag.chunking import ChunkingService, ChunkingSettings
from hybrid_rag.context.models import AssembledContext
from hybrid_rag.embedding import EmbeddingSettings
from hybrid_rag.embedding.sparse import SparseVectorData
from hybrid_rag.generation import (
    GenerationResult,
    SourceCard,
    TokenUsage,
    format_sse_event,
)
from hybrid_rag.generation.errors import ProviderError
from hybrid_rag.indexing import (
    IndexingService,
    IndexingSettings,
    VectorPoint,
)
from hybrid_rag.ingestion import (
    IngestionService,
    IngestionSettings,
    InMemoryDocumentRegistry,
)
from hybrid_rag.query.errors import QueryProcessingError
from hybrid_rag.reranking.models import RerankHit, RerankResult
from hybrid_rag.retrieval import RetrievalCandidate, RetrievalResult
from hybrid_rag.retrieval.errors import RetrievalError


# Document pipeline fakes ---------------------------------------------------
class FakeVectorStore:
    def __init__(self) -> None:
        self.points: dict[str, VectorPoint] = {}
        self.deleted: list[str] = []
        self.closed = False

    def upsert_points(
        self,
        points: Sequence[VectorPoint],
        *,
        batch_size: int | None = None,
        on_retry: Any = None,
    ) -> int:
        for point in points:
            self.points[point.point_id] = point
        return len(points)

    def delete_document(self, doc_id: str, *, on_retry: Any = None) -> int:
        self.deleted.append(doc_id)
        matching = [
            point_id
            for point_id, point in self.points.items()
            if point.payload.get("doc_id") == doc_id
        ]
        for point_id in matching:
            del self.points[point_id]
        return len(matching)

    def count_document(self, doc_id: str) -> int:
        return sum(1 for point in self.points.values() if point.payload.get("doc_id") == doc_id)

    def close(self) -> None:
        self.closed = True


class FakeDenseEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0]


class FakeSparseEmbedder:
    def embed_documents(self, texts: list[str]) -> list[SparseVectorData]:
        return [SparseVectorData(indices=[index], values=[1.0]) for index, _ in enumerate(texts)]

    def embed_query(self, query: str) -> SparseVectorData:
        return SparseVectorData(indices=[1], values=[1.0])


@dataclass
class DocumentEnvironment:
    client: TestClient
    container: APIContainer
    indexing: IndexingService
    ingestion: IngestionService
    registry: InMemoryDocumentRegistry
    store: FakeVectorStore
    upload_dir: Path


@contextmanager
def document_environment(
    tmp_path: Path,
    *,
    reranking_service: Any | None = None,
    **api_kwargs: Any,
) -> Iterator[DocumentEnvironment]:
    registry = InMemoryDocumentRegistry()
    ingestion = IngestionService(
        settings=IngestionSettings(
            registry_path=tmp_path / "registry.db",
            ocr_enabled=False,
        ),
        registry=registry,
    )
    store = FakeVectorStore()
    indexing_settings = IndexingSettings(
        state_backend="memory",
        vector_size=2,
    )
    indexing = IndexingService(
        settings=indexing_settings,
        embedding_settings=EmbeddingSettings(dense_batch_size=2, sparse_batch_size=2),
        store=store,
        dense_embedder=FakeDenseEmbedder(),
        sparse_embedder=FakeSparseEmbedder(),
        ingestion_service=ingestion,
        chunking_service=ChunkingService(
            settings=ChunkingSettings(chunk_size=80, overlap=10, min_chunk_tokens=1)
        ),
    )
    upload_dir = tmp_path / "uploads"
    defaults: dict[str, Any] = {
        "upload_dir": upload_dir,
        "rate_limit_enabled": False,
        "cors_origins": ["http://localhost:3000"],
    }
    defaults.update(api_kwargs)
    settings = APISettings(**defaults)
    kwargs: dict[str, Any] = {"indexing_service": indexing}
    if reranking_service is not None:
        kwargs["reranking_service"] = reranking_service
    container = APIContainer(settings, **kwargs)
    app = create_app(container=container)
    try:
        with TestClient(app) as client:
            yield DocumentEnvironment(
                client=client,
                container=container,
                indexing=indexing,
                ingestion=ingestion,
                registry=registry,
                store=store,
                upload_dir=upload_dir,
            )
    finally:
        container.close()
        indexing.close()
        ingestion.close()
        registry.close()


@pytest.fixture
def document_env(tmp_path: Path) -> Iterator[DocumentEnvironment]:
    with document_environment(tmp_path) as env:
        yield env


def _upload_text(
    env: DocumentEnvironment,
    content: bytes = (
        b"Hybrid retrieval combines dense and sparse search. "
        b"BM25 matches exact identifiers while embeddings capture paraphrase."
    ),
    *,
    filename: str = "notes.txt",
    title: str = "Manual",
) -> Any:
    return env.client.post(
        "/documents",
        files={"file": (filename, content, "text/plain")},
        data={"title": title, "tags": "rag, hybrid"},
    )


# Query/search pipeline fakes ----------------------------------------------
class FakeQueryProcessor:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def process(
        self,
        query: str,
        *,
        history: Sequence[Any] = (),
        filters: Any = None,
    ) -> Any:
        if query == "bad-query":
            raise QueryProcessingError("query could not be processed")
        self.calls.append({"query": query, "history": list(history), "filters": filters})
        return SimpleNamespace(standalone_query=query)


def _candidate(
    point_id: str = "p1",
    *,
    fused: float = 0.031,
    dense_rank: int = 1,
) -> RetrievalCandidate:
    return RetrievalCandidate(
        point_id=point_id,
        text="Hybrid retrieval combines dense and sparse search.",
        doc_id="doc-1",
        doc_title="Manual",
        source="manual.pdf",
        page_start=12,
        heading_path=["Chapter 2", "Indexing"],
        dense_score=0.82,
        sparse_score=0.45,
        dense_rank=dense_rank,
        sparse_rank=2,
        fused_score=fused,
        labels=["keyword", "semantic"],
        tags=["rag"],
        chunk_index=0,
    )


class FakeRetrievalService:
    def __init__(self) -> None:
        self.calls: list[Any] = []
        self.fail = False

    def retrieve(self, processed: Any) -> RetrievalResult:
        self.calls.append(processed)
        if self.fail:
            raise RetrievalError("retrieval backend unavailable")
        return RetrievalResult(
            query=processed.standalone_query,
            candidates=[_candidate("p1"), _candidate("p2", fused=0.02, dense_rank=2)],
            dense_count=2,
            sparse_count=2,
            fusion_method="rrf",
            rrf_k=60,
            fusion_top_n=30,
            server_side_fusion=True,
            deduplicated=1,
            mmr_applied=False,
            warnings=["retrieval warning"],
        )


class FakeRerankingService:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail = False

    def rerank_result(
        self,
        result: RetrievalResult,
        *,
        top_k: int | None = None,
    ) -> RerankResult:
        self.calls.append({"result": result, "top_k": top_k})
        if self.fail:
            raise RuntimeError("reranker exploded")
        limit = top_k or 2
        selected = result.candidates[:limit]
        hits = [
            RerankHit(
                candidate=candidate,
                rerank_score=1.25 - index * 0.25,
                rank=index + 1,
            )
            for index, candidate in enumerate(selected)
        ]
        return RerankResult(
            query=result.query,
            results=hits,
            top_k=limit,
            candidate_count=len(result.candidates),
            best_score=hits[0].rerank_score if hits else None,
            score_threshold=0.0,
            low_confidence=False,
            reranker="fake-reranker",
            model_name="fake-reranker-model",
            device="cpu",
            warnings=["rerank warning"],
        )


class FakeContextService:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def assemble_reranked(
        self,
        reranked: RerankResult,
        *,
        token_budget: int | None = None,
    ) -> AssembledContext:
        self.calls.append({"reranked": reranked, "token_budget": token_budget})
        return AssembledContext(
            query=reranked.query,
            context_text="assembled context",
            token_budget=token_budget or 3000,
            low_confidence=reranked.low_confidence,
        )


class FakeGenerationService:
    def __init__(self) -> None:
        self.generate_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []

    def _result(self, question: str, request_id: str | None) -> GenerationResult:
        return GenerationResult(
            request_id=request_id or "fake-request",
            question=question,
            answer="Hybrid retrieval combines dense and sparse search [1].",
            raw_answer="Hybrid retrieval combines dense and sparse search [1].",
            citations=[
                SourceCard(
                    tag="[1]",
                    chunk_id="p1",
                    doc_id="doc-1",
                    page=12,
                    source_filename="manual.pdf",
                    heading="Chapter 2 > Indexing",
                    snippet="Hybrid retrieval combines dense and sparse search.",
                )
            ],
            model="fake-model",
            attempts=1,
            usage=TokenUsage(
                prompt_tokens=20,
                completion_tokens=8,
                total_tokens=28,
            ),
            latency_ms=4.2,
            warnings=["generation warning"],
        )

    def generate(
        self,
        question: str,
        context: AssembledContext,
        *,
        history: Sequence[Any] = (),
        request_id: str | None = None,
        low_confidence: bool | None = None,
    ) -> GenerationResult:
        self.generate_calls.append(
            {
                "question": question,
                "context": context,
                "history": list(history),
                "request_id": request_id,
                "low_confidence": low_confidence,
            }
        )
        if question == "provider-error":
            raise ProviderError("upstream failed", retryable=False, status_code=500)
        return self._result(question, request_id)

    def stream_sse(
        self,
        question: str,
        context: AssembledContext,
        *,
        history: Sequence[Any] = (),
        request_id: str | None = None,
        low_confidence: bool | None = None,
    ) -> Iterator[str]:
        self.stream_calls.append(
            {
                "question": question,
                "context": context,
                "history": list(history),
                "request_id": request_id,
                "low_confidence": low_confidence,
            }
        )
        if question == "stream-error":
            yield format_sse_event(
                "error",
                {"error": "provider failed", "request_id": request_id},
            )
            return
        yield format_sse_event("token", {"text": "Hybrid "})
        yield format_sse_event("token", {"text": "answer [1]."})
        yield format_sse_event(
            "done",
            self._result(question, request_id).model_dump(mode="json"),
        )


@dataclass
class PipelineEnvironment:
    client: TestClient
    container: APIContainer
    query_processor: FakeQueryProcessor
    search_processor: FakeQueryProcessor
    retrieval: FakeRetrievalService
    reranking: FakeRerankingService
    context: FakeContextService
    generation: FakeGenerationService
    settings: APISettings


def make_pipeline_env(
    tmp_path: Path,
    *,
    settings: APISettings | None = None,
) -> PipelineEnvironment:
    query_processor = FakeQueryProcessor()
    search_processor = FakeQueryProcessor()
    retrieval = FakeRetrievalService()
    reranking = FakeRerankingService()
    context = FakeContextService()
    generation = FakeGenerationService()
    api_settings = settings or APISettings(
        upload_dir=tmp_path / "uploads",
        rate_limit_enabled=False,
    )
    container = APIContainer(
        api_settings,
        query_processor=query_processor,
        search_query_processor=search_processor,
        retrieval_service=retrieval,
        reranking_service=reranking,
        context_service=context,
        generation_service=generation,
    )
    app = create_app(container=container)
    client = TestClient(app)
    return PipelineEnvironment(
        client=client,
        container=container,
        query_processor=query_processor,
        search_processor=search_processor,
        retrieval=retrieval,
        reranking=reranking,
        context=context,
        generation=generation,
        settings=api_settings,
    )


@pytest.fixture
def pipeline_env(tmp_path: Path) -> Iterator[PipelineEnvironment]:
    env = make_pipeline_env(tmp_path)
    try:
        with env.client:
            yield env
    finally:
        env.container.close()


# Document endpoint tests ---------------------------------------------------
def test_upload_list_get_and_delete_document_lifecycle(
    document_env: DocumentEnvironment,
) -> None:
    content = (
        b"Hybrid retrieval combines dense and sparse search. "
        b"BM25 matches exact identifiers while embeddings capture paraphrase."
    )
    response = _upload_text(document_env, content)
    assert response.status_code == 202
    uploaded = response.json()
    doc_id = uploaded["doc_id"]
    job_id = uploaded["job_id"]
    assert doc_id.startswith("doc_")
    assert uploaded["filename"] == "notes.txt"
    assert uploaded["sha256"] == hashlib.sha256(content).hexdigest()
    assert uploaded["size_bytes"] == len(content)
    assert uploaded["status"] == "queued"
    assert list(document_env.upload_dir.iterdir()) == []

    job_response = document_env.client.get(f"/jobs/{job_id}")
    assert job_response.status_code == 200
    job = job_response.json()
    assert job["job_id"] == job_id
    assert job["doc_id"] == doc_id
    assert job["state"] == "done"
    assert job["status"] == "done"
    assert job["started_at"] is not None
    assert job["finished_at"] is not None

    detail_response = document_env.client.get(f"/documents/{doc_id}")
    assert detail_response.status_code == 200
    detail = detail_response.json()
    assert detail["doc_id"] == doc_id
    assert detail["source"] == "notes.txt"
    assert detail["filename"] == "notes.txt"
    assert detail["mime_type"] == "text/plain"
    assert detail["page_count"] == 1
    assert detail["chunk_count"] >= 1
    assert detail["status"] == "done"
    assert detail["job_id"] == job_id
    assert detail["size_bytes"] == len(content)
    assert document_env.store.count_document(doc_id) == detail["chunk_count"]

    list_response = document_env.client.get("/documents")
    assert list_response.status_code == 200
    listing = list_response.json()
    assert listing["total"] == 1
    assert listing["page"] == 1
    assert listing["page_size"] == 20
    item = listing["items"][0]
    assert item["doc_id"] == doc_id
    assert item["page_count"] == 1
    assert item["chunk_count"] == detail["chunk_count"]
    assert item["status"] == "done"

    paged = document_env.client.get("/documents", params={"page": 2, "page_size": 1})
    assert paged.status_code == 200
    assert paged.json()["total"] == 1
    assert paged.json()["items"] == []

    delete_response = document_env.client.delete(f"/documents/{doc_id}")
    assert delete_response.status_code == 200
    deleted = delete_response.json()
    assert deleted["doc_id"] == doc_id
    assert deleted["deleted"] is True
    assert deleted["removed_chunks"] == detail["chunk_count"]
    assert document_env.store.count_document(doc_id) == 0
    assert doc_id in document_env.store.deleted

    missing = document_env.client.get(f"/documents/{doc_id}")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "document_not_found"
    assert document_env.client.get("/documents").json()["total"] == 0
    assert document_env.client.delete(f"/documents/{doc_id}").status_code == 404


def test_reuploading_identical_content_reuses_doc_id_and_reindexes(
    document_env: DocumentEnvironment,
) -> None:
    first = _upload_text(document_env).json()
    second_response = _upload_text(document_env)
    assert second_response.status_code == 202
    second = second_response.json()
    assert second["doc_id"] == first["doc_id"]
    assert second["job_id"] != first["job_id"]
    detail = document_env.client.get(f"/documents/{first['doc_id']}").json()
    assert detail["status"] == "done"
    assert detail["chunk_count"] >= 1
    assert len(document_env.registry.list()) == 1


def test_upload_empty_and_oversized_files_are_rejected(tmp_path: Path) -> None:
    with document_environment(tmp_path, max_upload_size_bytes=20) as env:
        empty = env.client.post(
            "/documents",
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        assert empty.status_code == 400
        assert empty.json()["error"]["code"] == "empty_file"

        too_large = env.client.post(
            "/documents",
            files={"file": ("large.txt", b"x" * 21, "text/plain")},
        )
        assert too_large.status_code == 413
        error = too_large.json()["error"]
        assert error["code"] == "payload_too_large"
        assert error["details"]["max_upload_size_bytes"] == 20
        assert list(env.upload_dir.iterdir()) == []

        missing_file = env.client.post("/documents", data={"title": "No file"})
        assert missing_file.status_code == 422
        assert missing_file.json()["error"]["code"] == "validation_error"


def test_failed_background_ingestion_marks_job_failed_and_remains_deletable(
    document_env: DocumentEnvironment,
) -> None:
    response = document_env.client.post(
        "/documents",
        files={"file": ("payload.bin", b"\x00\x01\x02\x03binary", "application/octet-stream")},
    )
    assert response.status_code == 202
    uploaded = response.json()
    doc_id = uploaded["doc_id"]
    job_id = uploaded["job_id"]

    job = document_env.client.get(f"/jobs/{job_id}").json()
    assert job["state"] == "failed"
    assert job["status"] == "failed"
    assert job["error"]
    detail_response = document_env.client.get(f"/documents/{doc_id}")
    assert detail_response.status_code == 200
    detail = detail_response.json()
    assert detail["status"] == "failed"
    assert detail["page_count"] == 0
    assert detail["chunk_count"] == 0
    assert list(document_env.upload_dir.iterdir()) == []

    listing = document_env.client.get("/documents").json()
    assert listing["total"] == 1
    assert listing["items"][0]["doc_id"] == doc_id

    deleted = document_env.client.delete(f"/documents/{doc_id}")
    assert deleted.status_code == 200
    assert deleted.json()["removed_chunks"] == 0
    assert document_env.client.get(f"/documents/{doc_id}").status_code == 404
    assert document_env.client.get("/documents").json()["total"] == 0


def test_missing_document_and_job_return_consistent_404(
    document_env: DocumentEnvironment,
) -> None:
    doc_response = document_env.client.get("/documents/doc_missing")
    assert doc_response.status_code == 404
    assert doc_response.json()["error"]["code"] == "document_not_found"
    assert doc_response.json()["detail"] == "Document not found: doc_missing"

    job_response = document_env.client.get("/jobs/job_missing")
    assert job_response.status_code == 404
    assert job_response.json()["error"]["code"] == "job_not_found"

    delete_response = document_env.client.delete("/documents/doc_missing")
    assert delete_response.status_code == 404


# Query, streaming and search tests ----------------------------------------
def test_non_streaming_query_returns_answer_sources_and_usage(
    pipeline_env: PipelineEnvironment,
) -> None:
    response = pipeline_env.client.post(
        "/query",
        headers={"X-Request-ID": "req-test-query"},
        json={
            "query": "How does hybrid retrieval work?",
            "history": [
                {"role": "user", "content": "What is hybrid retrieval?"},
                {"role": "assistant", "content": "It combines dense and sparse."},
            ],
            "filters": {"doc_ids": ["doc-1"], "tags": ["rag"]},
            "top_k": 1,
            "token_budget": 1200,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert response.headers["x-request-id"] == "req-test-query"
    assert data["request_id"] == "req-test-query"
    assert data["question"] == "How does hybrid retrieval work?"
    assert data["answer"] == "Hybrid retrieval combines dense and sparse search [1]."
    assert len(data["sources"]) == 1
    assert data["sources"][0]["doc_id"] == "doc-1"
    assert data["sources"][0]["page"] == 12
    assert data["citations"] == data["sources"]
    assert data["closest_sources"] == []
    assert data["usage"] == {
        "prompt_tokens": 20,
        "completion_tokens": 8,
        "total_tokens": 28,
        "estimated": False,
    }
    assert data["model"] == "fake-model"
    assert data["abstained"] is False
    assert data["warnings"] == ["generation warning"]

    assert len(pipeline_env.query_processor.calls) == 1
    qcall = pipeline_env.query_processor.calls[0]
    assert qcall["query"] == "How does hybrid retrieval work?"
    assert qcall["filters"].doc_ids == ["doc-1"]
    assert [turn["role"] for turn in qcall["history"]] == ["user", "assistant"]

    assert pipeline_env.reranking.calls[0]["top_k"] == 1
    assert pipeline_env.context.calls[0]["token_budget"] == 1200
    gcall = pipeline_env.generation.generate_calls[0]
    assert gcall["request_id"] == "req-test-query"
    assert [message.role for message in gcall["history"]] == ["user", "assistant"]


def test_query_abstention_sources_fall_back_to_closest_sources(
    pipeline_env: PipelineEnvironment,
) -> None:
    original = pipeline_env.generation._result

    def abstain(question: str, request_id: str | None) -> GenerationResult:
        result = original(question, request_id)
        return result.model_copy(
            update={
                "answer": "I couldn\u2019t find this in the uploaded documents.",
                "citations": [],
                "closest_sources": result.citations,
                "abstained": True,
                "model": None,
                "attempts": 0,
            }
        )

    pipeline_env.generation._result = abstain  # type: ignore[method-assign]
    response = pipeline_env.client.post("/query", json={"query": "unknown?"})
    assert response.status_code == 200
    data = response.json()
    assert data["abstained"] is True
    assert data["sources"] == data["closest_sources"]
    assert len(data["sources"]) == 1


def test_query_stream_emits_sse_token_done_and_error_frames(
    pipeline_env: PipelineEnvironment,
) -> None:
    response = pipeline_env.client.post(
        "/query/stream",
        headers={"X-Request-ID": "req-stream-1"},
        json={"query": "How does hybrid retrieval work?", "top_k": 1},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"].startswith("no-cache")
    assert response.headers["x-request-id"] == "req-stream-1"
    body = response.text
    assert "event: token" in body
    assert "event: done" in body
    events = _parse_sse(body)
    assert [name for name, _ in events] == ["token", "token", "done"]
    assert events[0][1] == {"text": "Hybrid "}
    done_payload = events[-1][1]
    assert done_payload["answer"].endswith("[1].")
    assert done_payload["request_id"] == "req-stream-1"
    assert pipeline_env.generation.stream_calls[0]["request_id"] == "req-stream-1"
    assert pipeline_env.generation.generate_calls == []

    error_response = pipeline_env.client.post(
        "/query/stream",
        json={"query": "stream-error"},
    )
    assert error_response.status_code == 200
    error_events = _parse_sse(error_response.text)
    assert error_events[-1][0] == "error"
    assert error_events[-1][1]["error"] == "provider failed"


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    parsed: list[tuple[str, dict[str, Any]]] = []
    event_name = ""
    for line in text.splitlines():
        if line.startswith("event: "):
            event_name = line.removeprefix("event: ")
        elif line.startswith("data: "):
            payload = json.loads(line.removeprefix("data: "))
            parsed.append((event_name, payload))
    return parsed


def test_search_returns_ranked_chunks_and_per_stage_scores_without_llm(
    pipeline_env: PipelineEnvironment,
) -> None:
    response = pipeline_env.client.post(
        "/search",
        json={
            "query": "hybrid retrieval",
            "filters": {"tags": ["rag"]},
            "top_k": 2,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["query"] == "hybrid retrieval"
    assert data["total"] == 2
    assert data["dense_count"] == 2
    assert data["sparse_count"] == 2
    assert data["fusion_method"] == "rrf"
    assert data["server_side_fusion"] is True
    assert data["deduplicated"] == 1
    assert data["reranker"] == "fake-reranker"
    assert data["model_name"] == "fake-reranker-model"
    assert data["best_score"] == 1.25
    assert data["warnings"] == ["retrieval warning", "rerank warning"]
    results = data["results"]
    assert [item["rank"] for item in results] == [1, 2]
    assert results[0]["point_id"] == "p1"
    assert results[0]["chunk_id"] == "p1"
    assert results[0]["page"] == 12
    assert results[0]["dense_score"] == 0.82
    assert results[0]["sparse_score"] == 0.45
    assert results[0]["dense_rank"] == 1
    assert results[0]["sparse_rank"] == 2
    assert results[0]["fused_score"] == 0.031
    assert results[0]["rerank_score"] == 1.25
    assert results[0]["rerank_rank"] == 1
    assert results[0]["scores"] == {
        "dense_score": 0.82,
        "sparse_score": 0.45,
        "fused_score": 0.031,
        "rerank_score": 1.25,
    }
    assert results[1]["rerank_score"] == 1.0

    assert pipeline_env.query_processor.calls == []
    assert pipeline_env.generation.generate_calls == []
    assert pipeline_env.generation.stream_calls == []
    assert pipeline_env.search_processor.calls[0]["history"] == []
    assert pipeline_env.search_processor.calls[0]["filters"].tags == ["rag"]
    assert pipeline_env.reranking.calls[0]["top_k"] == 2


def test_search_query_processing_does_not_use_llm_by_default(tmp_path: Path) -> None:
    from hybrid_rag.query.config import QuerySettings

    container = APIContainer(
        APISettings(upload_dir=tmp_path / "uploads"),
        query_settings=QuerySettings(
            rewrite_enabled=True,
            expansion_mode="multi_query",
            llm_base_url="http://localhost:11434/v1",
        ),
    )
    try:
        search_processor = container.search_query_processor
        assert search_processor is not container.query_processor
        settings = search_processor.settings
        assert settings.rewrite_enabled is False
        assert settings.expansion_mode == "off"
        assert search_processor.llm is None
    finally:
        container.close()


def test_retrieval_error_before_streaming_returns_json_error(
    pipeline_env: PipelineEnvironment,
) -> None:
    pipeline_env.retrieval.fail = True
    response = pipeline_env.client.post(
        "/query/stream",
        json={"query": "hybrid retrieval"},
    )
    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "retrieval_failed"
    assert error["request_id"] == response.headers["x-request-id"]


def test_validation_query_processing_and_provider_errors_are_consistent(
    pipeline_env: PipelineEnvironment,
) -> None:
    invalid = pipeline_env.client.post("/query", json={"query": "   "})
    assert invalid.status_code == 422
    payload = invalid.json()
    assert payload["detail"] == "Request validation failed."
    assert payload["error"]["code"] == "validation_error"
    assert payload["error"]["request_id"] == invalid.headers["x-request-id"]
    assert payload["error"]["details"]

    extra = pipeline_env.client.post(
        "/search",
        json={"query": "hybrid", "unexpected": True},
    )
    assert extra.status_code == 422
    assert extra.json()["error"]["code"] == "validation_error"

    bad_query = pipeline_env.client.post("/query", json={"query": "bad-query"})
    assert bad_query.status_code == 422
    assert bad_query.json()["error"]["code"] == "query_processing_failed"

    provider = pipeline_env.client.post("/query", json={"query": "provider-error"})
    assert provider.status_code == 502
    assert provider.json()["error"]["code"] == "generation_failed"

    unknown = pipeline_env.client.get("/does-not-exist")
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == "not_found"
    assert "request_id" in unknown.json()["error"]


# Request ID, CORS and authentication/rate limiting ------------------------
def test_request_id_generation_echo_and_invalid_header_fallback(
    pipeline_env: PipelineEnvironment,
) -> None:
    generated = pipeline_env.client.get("/health")
    assert generated.status_code == 200
    assert generated.headers["x-request-id"].startswith("req_")
    assert generated.json()["status"] == "ok"
    assert generated.json()["service"] == "hybrid-rag-api"

    supplied = pipeline_env.client.get(
        "/health",
        headers={"X-Request-ID": "client.request-id:42"},
    )
    assert supplied.headers["x-request-id"] == "client.request-id:42"

    invalid = pipeline_env.client.get("/health", headers={"X-Request-ID": "bad id!"})
    assert invalid.headers["x-request-id"].startswith("req_")
    assert invalid.headers["x-request-id"] != "bad id!"


def test_cors_preflight_and_error_responses_include_request_id(
    pipeline_env: PipelineEnvironment,
) -> None:
    preflight = pipeline_env.client.options(
        "/search",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-api-key",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "x-request-id" in preflight.headers

    actual = pipeline_env.client.get(
        "/health",
        headers={"Origin": "http://localhost:3000"},
    )
    assert actual.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "x-request-id" in actual.headers

    disallowed = pipeline_env.client.get(
        "/health",
        headers={"Origin": "http://evil.test"},
    )
    assert "access-control-allow-origin" not in disallowed.headers


def test_optional_api_key_authentication_and_per_key_rate_limits(
    tmp_path: Path,
) -> None:
    settings = APISettings(
        upload_dir=tmp_path / "uploads",
        api_keys=["key-a", "key-b"],
        rate_limit_enabled=True,
        rate_limit_requests=2,
        rate_limit_window_seconds=60.0,
    )
    env = make_pipeline_env(tmp_path, settings=settings)
    try:
        with env.client:
            # Health probes stay public even when keys are configured.
            assert env.client.get("/health").status_code == 200

            missing = env.client.post("/search", json={"query": "hybrid"})
            assert missing.status_code == 401
            assert missing.json()["error"]["code"] == "unauthorized"
            assert "www-authenticate" in missing.headers

            wrong = env.client.post(
                "/search",
                headers={"X-API-Key": "wrong"},
                json={"query": "hybrid"},
            )
            assert wrong.status_code == 401
            assert wrong.json()["error"]["code"] == "invalid_api_key"

            first = env.client.post(
                "/search",
                headers={"X-API-Key": "key-a"},
                json={"query": "hybrid"},
            )
            second = env.client.post(
                "/search",
                headers={"X-API-Key": "key-a"},
                json={"query": "hybrid"},
            )
            third = env.client.post(
                "/search",
                headers={"X-API-Key": "key-a"},
                json={"query": "hybrid"},
            )
            assert first.status_code == second.status_code == 200
            assert first.headers["x-ratelimit-limit"] == "2"
            assert first.headers["x-ratelimit-remaining"] == "1"
            assert second.headers["x-ratelimit-remaining"] == "0"
            assert third.status_code == 429
            assert third.json()["error"]["code"] == "rate_limit_exceeded"
            assert third.headers["retry-after"] == "60"

            # A different key has an independent bucket.
            other = env.client.post(
                "/search",
                headers={"Authorization": "Bearer key-b"},
                json={"query": "hybrid"},
            )
            assert other.status_code == 200
            assert other.headers["x-ratelimit-remaining"] == "1"
    finally:
        env.container.close()


def test_anonymous_clients_are_rate_limited_when_auth_is_disabled(
    tmp_path: Path,
) -> None:
    settings = APISettings(
        upload_dir=tmp_path / "uploads",
        rate_limit_enabled=True,
        rate_limit_requests=1,
        rate_limit_window_seconds=60.0,
    )
    env = make_pipeline_env(tmp_path, settings=settings)
    try:
        with env.client:
            first = env.client.post("/search", json={"query": "hybrid"})
            second = env.client.post("/search", json={"query": "hybrid"})
            assert first.status_code == 200
            assert second.status_code == 429
    finally:
        env.container.close()


# Readiness ----------------------------------------------------------------
def test_health_and_ready_report_dependencies_and_failures(tmp_path: Path) -> None:
    reranking = FakeRerankingService()
    with document_environment(tmp_path, reranking_service=reranking) as env:
        health = env.client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        ready = env.client.get("/ready")
        assert ready.status_code == 200
        data = ready.json()
        assert data["status"] == "ready"
        checks = data["checks"]
        assert checks["qdrant"]["status"] == "ok"
        assert checks["database"]["status"] == "ok"
        assert checks["models"]["status"] == "ok"
        assert checks["models"]["dense"]["status"] == "ok"
        assert checks["models"]["sparse"]["status"] == "ok"
        assert checks["models"]["reranker"]["status"] == "ok"
        assert all(
            item["latency_ms"] >= 0
            for item in [
                checks["qdrant"],
                checks["database"],
                checks["models"]["dense"],
                checks["models"]["sparse"],
                checks["models"]["reranker"],
            ]
        )

        class FailingQdrant:
            def count_document(self, doc_id: str) -> int:
                raise RuntimeError("qdrant unavailable")

        class FailingDatabase:
            def get(self, doc_id: str) -> Any:
                raise RuntimeError("database unavailable")

        class FailingEmbedder:
            pass

        env.indexing.store = FailingQdrant()  # type: ignore[assignment]
        env.indexing.document_states = FailingDatabase()  # type: ignore[assignment]
        env.indexing.dense = FailingEmbedder()  # type: ignore[assignment]
        env.indexing.sparse = FailingEmbedder()  # type: ignore[assignment]
        env.container._reranking = object()  # type: ignore[assignment]

        failed = env.client.get("/ready")
        assert failed.status_code == 503
        failed_data = failed.json()
        assert failed_data["status"] == "not_ready"
        checks = failed_data["checks"]
        assert checks["qdrant"]["status"] == "error"
        assert "qdrant unavailable" in checks["qdrant"]["detail"]
        assert checks["database"]["status"] == "error"
        assert "database unavailable" in checks["database"]["detail"]
        assert checks["models"]["status"] == "error"
        assert checks["models"]["dense"]["status"] == "error"
        assert checks["models"]["sparse"]["status"] == "error"
        assert checks["models"]["reranker"]["status"] == "error"

        # Liveness remains independent of readiness.
        assert env.client.get("/health").status_code == 200


def test_docs_can_be_disabled(tmp_path: Path) -> None:
    env = make_pipeline_env(
        tmp_path,
        settings=APISettings(
            upload_dir=tmp_path / "uploads",
            docs_enabled=False,
            rate_limit_enabled=False,
        ),
    )
    try:
        with env.client:
            assert env.client.get("/docs").status_code == 404
            assert env.client.get("/openapi.json").status_code == 404
    finally:
        env.container.close()


# Entry point --------------------------------------------------------------
def test_api_cli_parser_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    from hybrid_rag import api_cli

    parser = api_cli.build_parser()
    args = parser.parse_args(["--host", "127.0.0.1", "--port", "9999"])
    assert args.host == "127.0.0.1"
    assert args.port == 9999
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0
    assert "hybrid-rag-serve" in capsys.readouterr().out
