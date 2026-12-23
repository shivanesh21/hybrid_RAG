"""Dependency container wiring the API to pipeline services and settings.

All costly components (Qdrant clients, embedders, cross-encoder, LLM clients)
are created lazily on first use, which keeps application startup and unit tests
lightweight.  Every service can also be injected, which is how API tests run
without a live Qdrant, PostgreSQL, model download or LLM endpoint.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from hybrid_rag.api.auth import RateLimiter
from hybrid_rag.api.config import APISettings, load_api_settings
from hybrid_rag.api.schemas import (
    CheckResult,
    DocumentSummary,
    ModelChecks,
    ReadinessChecks,
    ReadinessResponse,
)
from hybrid_rag.context.config import ContextSettings, load_context_settings
from hybrid_rag.context.service import ContextAssemblyService
from hybrid_rag.embedding.config import EmbeddingSettings, load_embedding_settings
from hybrid_rag.generation.config import GenerationSettings, load_generation_settings
from hybrid_rag.generation.service import GenerationService
from hybrid_rag.indexing.config import IndexingSettings, load_indexing_settings
from hybrid_rag.indexing.errors import JobNotFoundError
from hybrid_rag.indexing.models import Job
from hybrid_rag.indexing.service import IndexingService
from hybrid_rag.ingestion.config import IngestionSettings, load_ingestion_settings
from hybrid_rag.ingestion.registry import (
    DocumentRecord,
    DocumentRegistry,
    InMemoryDocumentRegistry,
)
from hybrid_rag.ingestion.service import IngestionService
from hybrid_rag.query.config import QuerySettings, load_query_settings
from hybrid_rag.query.service import QueryProcessor
from hybrid_rag.reranking.config import RerankSettings, load_rerank_settings
from hybrid_rag.reranking.service import RerankingService
from hybrid_rag.retrieval.config import RetrievalSettings, load_retrieval_settings
from hybrid_rag.retrieval.service import RetrievalService

logger = logging.getLogger("hybrid_rag.api")


class APIContainer:
    """Lazy service graph plus document catalogue and readiness helpers."""

    def __init__(
        self,
        settings: APISettings | None = None,
        *,
        config_path: str | Path | None = None,
        ingestion_settings: IngestionSettings | None = None,
        indexing_settings: IndexingSettings | None = None,
        embedding_settings: EmbeddingSettings | None = None,
        query_settings: QuerySettings | None = None,
        retrieval_settings: RetrievalSettings | None = None,
        rerank_settings: RerankSettings | None = None,
        context_settings: ContextSettings | None = None,
        generation_settings: GenerationSettings | None = None,
        indexing_service: IndexingService | None = None,
        ingestion_service: IngestionService | None = None,
        registry: DocumentRegistry | None = None,
        query_processor: QueryProcessor | None = None,
        search_query_processor: QueryProcessor | None = None,
        retrieval_service: RetrievalService | None = None,
        reranking_service: RerankingService | None = None,
        context_service: ContextAssemblyService | None = None,
        generation_service: GenerationService | None = None,
        rate_limiter: RateLimiter | None = None,
        rate_limit_clock: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings or load_api_settings(config_path)
        self.config_path = Path(config_path) if config_path is not None else None

        self.ingestion_settings = ingestion_settings or load_ingestion_settings(config_path)
        self.indexing_settings = indexing_settings or load_indexing_settings(config_path)
        self.embedding_settings = embedding_settings or load_embedding_settings(config_path)
        self.query_settings = query_settings or load_query_settings(config_path)
        self.retrieval_settings = retrieval_settings or load_retrieval_settings(config_path)
        self.rerank_settings = rerank_settings or load_rerank_settings(config_path)
        self.context_settings = context_settings or load_context_settings(config_path)
        self.generation_settings = generation_settings or load_generation_settings(config_path)

        self._registry = registry
        self._owns_fallback_registry = False
        self._ingestion = ingestion_service
        self._owns_ingestion = False
        self._indexing = indexing_service
        self._owns_indexing = False

        self._query_processor = query_processor
        self._owns_query_processor = False
        self._query_processor_explicit = query_processor is not None
        self._search_query_processor = search_query_processor
        self._owns_search_processor = False
        self._retrieval = retrieval_service
        self._owns_retrieval = False
        self._reranking = reranking_service
        self._owns_reranking = False
        self._context = context_service
        self._owns_context = False
        self._generation = generation_service
        self._owns_generation = False

        self.rate_limiter = rate_limiter or RateLimiter(
            self.settings.rate_limit_requests,
            self.settings.rate_limit_window_seconds,
            clock=rate_limit_clock,
        )
        self._deleted_doc_ids: set[str] = set()
        self._closed = False

    # Lazy services ---------------------------------------------------------
    @property
    def indexing(self) -> IndexingService:
        if self._indexing is None:
            if self._ingestion is None:
                self._ingestion = IngestionService(
                    settings=self.ingestion_settings,
                    registry=self._registry,
                )
                self._owns_ingestion = True
            self._indexing = IndexingService(
                settings=self.indexing_settings,
                embedding_settings=self.embedding_settings,
                ingestion_service=self._ingestion,
            )
            self._owns_indexing = True
        return self._indexing

    @property
    def registry(self) -> DocumentRegistry:
        if self._registry is not None:
            return self._registry
        ingestion = self._ingestion
        if ingestion is None:
            injection = getattr(self._indexing, "ingestion", None)
            ingestion = injection if injection is not None else None
        registry = getattr(ingestion, "registry", None) if ingestion is not None else None
        if registry is None and self._indexing is not None:
            registry = getattr(self._indexing, "registry", None)
        if registry is None:
            if self._indexing is not None:
                # An injected indexing double without an ingestion registry:
                # keep catalogue endpoints functional with an in-memory list.
                self._registry = InMemoryDocumentRegistry()
                self._owns_fallback_registry = True
                return self._registry
            registry = self.indexing.ingestion.registry
        self._registry = registry
        return registry

    @property
    def query_processor(self) -> QueryProcessor:
        if self._query_processor is None:
            self._query_processor = QueryProcessor(settings=self.query_settings)
            self._owns_query_processor = True
        return self._query_processor

    @property
    def search_query_processor(self) -> QueryProcessor:
        if self._search_query_processor is None:
            if self._query_processor_explicit and self._query_processor is not None:
                # Respect an explicitly injected processor in unit tests.
                self._search_query_processor = self._query_processor
            else:
                # Search is explicitly retrieval-only: disable LLM rewriting
                # and expansion regardless of the general query settings.
                search_settings = self.query_settings.model_copy(
                    update={
                        "rewrite_enabled": False,
                        "expansion_mode": "off",
                        "llm_base_url": None,
                    }
                )
                self._search_query_processor = QueryProcessor(settings=search_settings)
                self._owns_search_processor = True
        return self._search_query_processor

    @property
    def retrieval(self) -> RetrievalService:
        if self._retrieval is None:
            self._retrieval = RetrievalService(
                settings=self.retrieval_settings,
                indexing_settings=self.indexing_settings,
                embedding_settings=self.embedding_settings,
            )
            self._owns_retrieval = True
        return self._retrieval

    @property
    def reranking(self) -> RerankingService:
        if self._reranking is None:
            self._reranking = RerankingService(settings=self.rerank_settings)
            self._owns_reranking = True
        return self._reranking

    @property
    def context(self) -> ContextAssemblyService:
        if self._context is None:
            self._context = ContextAssemblyService(
                settings=self.context_settings,
                indexing_settings=self.indexing_settings,
            )
            self._owns_context = True
        return self._context

    @property
    def generation(self) -> GenerationService:
        if self._generation is None:
            self._generation = GenerationService(settings=self.generation_settings)
            self._owns_generation = True
        return self._generation

    # Uploads ---------------------------------------------------------------
    @property
    def upload_dir(self) -> Path:
        return Path(self.settings.upload_dir)

    @property
    def upload_limit_bytes(self) -> int:
        ingestion_limit = self.ingestion_settings.max_file_size_bytes
        if self.settings.max_upload_size_bytes is None:
            return ingestion_limit
        return min(self.settings.max_upload_size_bytes, ingestion_limit)

    def prepare_upload_dir(self) -> Path:
        directory = self.upload_dir
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def mark_upload_pending(self, doc_id: str) -> None:
        self._deleted_doc_ids.discard(doc_id)

    def process_upload(
        self,
        *,
        job_id: str,
        temp_path: Path,
        filename: str,
        title: str | None,
        tags: list[str],
        declared_mime_type: str | None,
    ) -> None:
        """Background ingestion task; always removes the temporary upload."""

        try:
            self.indexing.index_source(
                temp_path,
                declared_mime_type=declared_mime_type,
                doc_title=title,
                tags=tags,
                deduplicate=False,
                source_name=filename,
                source_label=filename,
                job_id=job_id,
            )
        except Exception:
            logger.exception(
                "upload ingestion failed job_id=%s doc_source=%s",
                job_id,
                filename,
            )
        finally:
            with contextlib.suppress(OSError):
                temp_path.unlink(missing_ok=True)

    # Document catalogue ----------------------------------------------------
    def _latest_job_for_doc(self, doc_id: str) -> Job | None:
        tracker = getattr(self.indexing, "jobs", None)
        lister = getattr(tracker, "list_jobs", None)
        if callable(lister):
            jobs = list(lister(doc_id=doc_id, limit=1))
            return jobs[0] if jobs else None
        return None

    def _all_jobs(self) -> list[Job]:
        tracker = getattr(self.indexing, "jobs", None)
        lister = getattr(tracker, "list_jobs", None)
        if callable(lister):
            return list(lister())
        return []

    def _state_for_doc(self, doc_id: str) -> Any | None:
        states = getattr(self.indexing, "document_states", None)
        getter = getattr(states, "get", None)
        if callable(getter):
            return getter(doc_id)
        return None

    def _registry_get(self, doc_id: str) -> DocumentRecord | None:
        registry = self.registry
        getter = getattr(registry, "get", None)
        if callable(getter):
            record = getter(doc_id)
            return record if isinstance(record, DocumentRecord) or record is not None else None
        for record in registry.list():
            if record.doc_id == doc_id:
                return record
        return None

    def _summary(
        self,
        doc_id: str,
        *,
        record: DocumentRecord | None,
        job: Job | None,
    ) -> DocumentSummary:
        state = self._state_for_doc(doc_id)
        source = record.source if record is not None else (job.source if job is not None else "")
        created_at = (
            record.created_at
            if record is not None
            else (job.created_at if job is not None else None)
        )
        updated_at = (
            state.updated_at
            if state is not None
            else (job.updated_at if job is not None else created_at)
        )
        if job is not None:
            status = job.state.value
            job_id: str | None = job.job_id
            error = job.error
        elif state is not None:
            status = "indexed"
            job_id = None
            error = None
        else:
            status = "unknown"
            job_id = None
            error = None
        return DocumentSummary(
            doc_id=doc_id,
            source=source,
            filename=_filename_from_source(source, fallback=doc_id),
            mime_type=record.mime_type if record is not None else None,
            size_bytes=record.size_bytes if record is not None else 0,
            page_count=record.page_count if record is not None else 0,
            chunk_count=int(state.point_count) if state is not None else 0,
            status=status,
            job_id=job_id,
            sha256=(
                record.sha256 if record is not None else (job.sha256 if job is not None else None)
            ),
            created_at=created_at,
            updated_at=updated_at,
            error=error,
        )

    def list_documents(self, *, page: int, page_size: int) -> tuple[list[DocumentSummary], int]:
        registry = self.registry
        records: list[DocumentRecord] = list(registry.list())
        jobs = self._all_jobs()

        latest_by_doc: dict[str, Job] = {}
        for job in sorted(
            jobs,
            key=lambda item: (item.created_at, item.job_id),
            reverse=True,
        ):
            if job.doc_id and job.doc_id not in latest_by_doc:
                latest_by_doc[job.doc_id] = job

        summaries: dict[str, DocumentSummary] = {}
        for record in records:
            if record.doc_id in self._deleted_doc_ids:
                # A registry record wins over an in-memory deletion tombstone
                # if content was re-ingested outside this process.
                self._deleted_doc_ids.discard(record.doc_id)
            summaries[record.doc_id] = self._summary(
                record.doc_id,
                record=record,
                job=latest_by_doc.get(record.doc_id),
            )
        for doc_id, job in latest_by_doc.items():
            if doc_id in summaries or doc_id in self._deleted_doc_ids:
                continue
            summaries[doc_id] = self._summary(doc_id, record=None, job=job)

        ordered = sorted(
            summaries.values(),
            key=lambda item: (
                item.created_at or datetime.min.replace(tzinfo=UTC),
                item.doc_id,
            ),
            reverse=True,
        )
        total = len(ordered)
        start = (page - 1) * page_size
        return ordered[start : start + page_size], total

    def get_document(self, doc_id: str) -> DocumentSummary | None:
        record = self._registry_get(doc_id)
        job = self._latest_job_for_doc(doc_id)
        if record is None:
            if doc_id in self._deleted_doc_ids:
                return None
            if job is None and self._state_for_doc(doc_id) is None:
                return None
        elif doc_id in self._deleted_doc_ids:
            self._deleted_doc_ids.discard(doc_id)
        return self._summary(doc_id, record=record, job=job)

    def delete_document(self, doc_id: str) -> int | None:
        record = self._registry_get(doc_id)
        state = self._state_for_doc(doc_id)
        if record is None and state is None and doc_id in self._deleted_doc_ids:
            return None
        job = self._latest_job_for_doc(doc_id)
        if record is None and state is None and job is None:
            return None
        removed = int(self.indexing.remove_document(doc_id))
        if record is not None:
            self.registry.delete(doc_id)
        self._deleted_doc_ids.add(doc_id)
        return removed

    # Probes ----------------------------------------------------------------
    def readiness(self) -> ReadinessResponse:
        qdrant = _timed_check(self._check_qdrant)
        database = _timed_check(self._check_database)
        dense = _timed_check(self._check_dense_model)
        sparse = _timed_check(self._check_sparse_model)
        reranker = _timed_check(self._check_reranker)
        models = ModelChecks(
            status=("ok" if dense.status == sparse.status == reranker.status == "ok" else "error"),
            dense=dense,
            sparse=sparse,
            reranker=reranker,
        )
        checks = ReadinessChecks(qdrant=qdrant, database=database, models=models)
        ready = qdrant.status == database.status == models.status == "ok"
        return ReadinessResponse(
            status="ready" if ready else "not_ready",
            checks=checks,
        )

    def _check_qdrant(self) -> None:
        store = getattr(self.indexing, "store", None)
        if store is None:
            raise RuntimeError("Indexing service has no vector store configured")
        client = getattr(store, "client", None)
        if client is not None:
            get_collections = getattr(client, "get_collections", None)
            if callable(get_collections):
                get_collections()
                return
            collection_exists = getattr(client, "collection_exists", None)
            if callable(collection_exists):
                collection_exists(self.indexing_settings.collection_name)
                return
        count_document = getattr(store, "count_document", None)
        if callable(count_document):
            count_document("__readiness_probe__")
            return
        raise RuntimeError("Vector store does not expose a Qdrant client or count method")

    def _check_database(self) -> None:
        states = getattr(self.indexing, "document_states", None)
        getter = getattr(states, "get", None)
        if callable(getter):
            getter("__readiness_probe__")
            return
        tracker = getattr(self.indexing, "jobs", None)
        get_job = getattr(tracker, "get_job", None)
        if callable(get_job):
            try:
                get_job("__readiness_probe__")
            except JobNotFoundError:
                return
            return
        raise RuntimeError("No job or document-state database is configured")

    def _check_dense_model(self) -> None:
        dense = getattr(self.indexing, "dense", None)
        if dense is None:
            raise RuntimeError("Dense embedder is not configured")
        if hasattr(dense, "model"):
            _ = dense.model
            return
        if callable(getattr(dense, "embed_documents", None)):
            return
        raise RuntimeError("Dense embedder has neither a model nor embed_documents()")

    def _check_sparse_model(self) -> None:
        sparse = getattr(self.indexing, "sparse", None)
        if sparse is None:
            raise RuntimeError("Sparse embedder is not configured")
        if hasattr(sparse, "model"):
            _ = sparse.model
            return
        if callable(getattr(sparse, "embed_documents", None)):
            return
        raise RuntimeError("Sparse embedder has neither a model nor embed_documents()")

    def _check_reranker(self) -> None:
        service = self.reranking
        worker = getattr(service, "reranker", None)
        if worker is None:
            if callable(getattr(service, "rerank", None)) or callable(
                getattr(service, "rerank_result", None)
            ):
                return
            raise RuntimeError("Reranking service is not configured")
        warm_up = getattr(worker, "warm_up", None)
        if callable(warm_up):
            warm_up()
            return
        if hasattr(worker, "model"):
            _ = worker.model
            return
        if callable(getattr(worker, "rerank", None)):
            return
        raise RuntimeError("Reranker does not expose warm_up(), model or rerank()")

    # Shutdown --------------------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        seen: set[int] = set()

        def _close_owned(service: Any, owned: bool) -> None:
            if not owned or service is None or id(service) in seen:
                return
            seen.add(id(service))
            close = getattr(service, "close", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    close()

        _close_owned(self._generation, self._owns_generation)
        _close_owned(self._context, self._owns_context)
        _close_owned(self._reranking, self._owns_reranking)
        _close_owned(self._retrieval, self._owns_retrieval)
        _close_owned(self._search_query_processor, self._owns_search_processor)
        _close_owned(self._query_processor, self._owns_query_processor)
        _close_owned(self._indexing, self._owns_indexing)
        _close_owned(self._ingestion, self._owns_ingestion)
        _close_owned(self._registry, self._owns_fallback_registry)


def _timed_check(check: Callable[[], None]) -> CheckResult:
    started = time.perf_counter()
    try:
        check()
    except Exception as exc:
        elapsed = max(0.0, (time.perf_counter() - started) * 1000.0)
        detail = f"{type(exc).__name__}: {exc}"
        if len(detail) > 500:
            detail = detail[:497] + "..."
        return CheckResult(status="error", detail=detail, latency_ms=elapsed)
    elapsed = max(0.0, (time.perf_counter() - started) * 1000.0)
    return CheckResult(status="ok", latency_ms=elapsed)


def _filename_from_source(source: str, *, fallback: str) -> str:
    if not source:
        return fallback
    if source.startswith(("http://", "https://")):
        name = Path(unquote(urlparse(source).path)).name
        return name or fallback
    name = Path(source).name
    return name or fallback
