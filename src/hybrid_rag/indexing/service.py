"""End-to-end embedding and indexing orchestration.

The service owns the ``queued → parsing → chunking → embedding → indexing →
done/failed`` lifecycle.  Parsing and chunking are delegated to Modules 1 and
2; this module only adds both vector representations and Qdrant persistence.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from hybrid_rag.chunking.service import ChunkingService
from hybrid_rag.embedding.config import EmbeddingSettings, load_embedding_settings
from hybrid_rag.embedding.dense import BgeEmbedder
from hybrid_rag.embedding.protocols import DenseEmbedder, SparseEmbedder
from hybrid_rag.embedding.sparse import FastEmbedSparseEmbedder, SparseVectorData
from hybrid_rag.indexing.config import IndexingSettings, load_indexing_settings
from hybrid_rag.indexing.errors import IndexingError
from hybrid_rag.indexing.jobs import (
    DocumentStateStore,
    InMemoryDocumentStateStore,
    InMemoryJobTracker,
    JobTracker,
    PostgresDocumentStateStore,
    PostgresJobTracker,
)
from hybrid_rag.indexing.models import (
    DocumentIndexState,
    IndexOutcome,
    Job,
    JobState,
)
from hybrid_rag.indexing.points import build_vector_point, source_type_from_mime
from hybrid_rag.indexing.store import QdrantVectorStore, VectorStore
from hybrid_rag.ingestion.models import IngestionResult
from hybrid_rag.ingestion.service import IngestionService


class IndexingService:
    """Embed chunks and store both dense and sparse vectors in Qdrant.

    By default the service uses PostgreSQL for job and document state, and
    lazily loads the BGE and BM25 models.  Every dependency can be injected,
    which keeps unit tests fast and offline::

        service = IndexingService(
            job_tracker=InMemoryJobTracker(),
            document_state_store=InMemoryDocumentStateStore(),
            store=fake_store,
            dense_embedder=fake_dense,
            sparse_embedder=fake_sparse,
        )
    """

    def __init__(
        self,
        settings: IndexingSettings | None = None,
        embedding_settings: EmbeddingSettings | None = None,
        *,
        config_path: str | Path | None = None,
        store: VectorStore | None = None,
        dense_embedder: DenseEmbedder | None = None,
        sparse_embedder: SparseEmbedder | None = None,
        job_tracker: JobTracker | None = None,
        document_state_store: DocumentStateStore | None = None,
        ingestion_service: IngestionService | None = None,
        chunking_service: ChunkingService | None = None,
    ) -> None:
        self.settings = settings or load_indexing_settings(config_path)
        self.embedding_settings = embedding_settings or load_embedding_settings(config_path)
        self.store = store or QdrantVectorStore(self.settings)
        self.dense = dense_embedder or BgeEmbedder.instance(self.embedding_settings)
        self.sparse = sparse_embedder or FastEmbedSparseEmbedder.instance(self.embedding_settings)
        self.jobs = job_tracker or self._create_job_tracker()
        self.document_states = document_state_store or self._create_document_store()

        self._owns_ingestion = ingestion_service is None
        self.ingestion = ingestion_service or IngestionService()
        self.chunking = chunking_service or ChunkingService()

    def _create_job_tracker(self) -> JobTracker:
        if self.settings.state_backend == "memory":
            return InMemoryJobTracker()
        return PostgresJobTracker(self.settings.postgres_dsn)

    def _create_document_store(self) -> DocumentStateStore:
        if self.settings.state_backend == "memory":
            return InMemoryDocumentStateStore()
        return PostgresDocumentStateStore(self.settings.postgres_dsn)

    def index_source(
        self,
        source: str | Path,
        *,
        declared_mime_type: str | None = None,
        doc_title: str | None = None,
        tags: Sequence[str] = (),
        deduplicate: bool = False,
        source_name: str | None = None,
        source_label: str | None = None,
        job_id: str | None = None,
    ) -> IndexOutcome:
        """Parse, chunk, embed and index one local file or URL.

        ``deduplicate=False`` (the default) lets the same content be parsed
        again so an existing document can be re-indexed after chunking or model
        changes.  Index-level idempotency is handled through chunk point IDs.

        ``job_id`` resumes an already queued job (as created by the upload API
        before background ingestion starts).  ``source_name`` and
        ``source_label`` let uploads validate and record the original filename
        instead of the temporary file path.
        """

        job = self._resolve_job(
            job_id,
            source=str(source_label or source),
        )
        try:
            job = self.jobs.transition(job.job_id, JobState.PARSING)
            if source_name is not None or source_label is not None:
                result = self.ingestion.ingest(
                    source,
                    declared_mime_type=declared_mime_type,
                    deduplicate=deduplicate,
                    source_name=source_name,
                    source_label=source_label,
                )
            else:
                result = self.ingestion.ingest(
                    source,
                    declared_mime_type=declared_mime_type,
                    deduplicate=deduplicate,
                )
            job = self.jobs.update_job(
                job.job_id,
                doc_id=result.document.doc_id,
                sha256=result.document.sha256,
            )
            if result.status != "indexed" or not result.blocks:
                raise IndexingError(
                    "Ingestion returned a duplicate without blocks. "
                    "Use deduplicate=False to parse and index the document again."
                )
            return self._index_parsed_result(
                result,
                job=job,
                doc_title=doc_title,
                tags=tags,
            )
        except Exception as exc:
            self._fail_job(job, exc)
            raise

    def _resolve_job(self, job_id: str | None, *, source: str) -> Job:
        if job_id is None:
            return self.jobs.create_job(source=source)
        job = self.jobs.get_job(job_id)
        if job.state is not JobState.QUEUED:
            raise IndexingError(f"Job {job_id} is {job.state.value}; expected a queued job.")
        return job

    def index_result(
        self,
        result: IngestionResult,
        *,
        doc_title: str | None = None,
        tags: Sequence[str] = (),
        doc_id: str | None = None,
    ) -> IndexOutcome:
        """Index an already parsed :class:`IngestionResult`.

        Passing ``doc_id`` overrides the content-hash-derived id.  A stable id
        is useful when the same logical document should replace its old points
        after its content hash changes.
        """

        resolved_doc_id = doc_id or result.document.doc_id
        job = self.jobs.create_job(
            source=result.document.source,
            doc_id=resolved_doc_id,
            sha256=result.document.sha256,
        )
        try:
            # Parsing has already happened; record the stage for a complete
            # lifecycle before moving on to chunking.
            job = self.jobs.transition(job.job_id, JobState.PARSING)
            return self._index_parsed_result(
                result,
                job=job,
                doc_title=doc_title,
                tags=tags,
                doc_id=resolved_doc_id,
            )
        except Exception as exc:
            self._fail_job(job, exc)
            raise

    def _index_parsed_result(
        self,
        result: IngestionResult,
        *,
        job: Job,
        doc_title: str | None,
        tags: Sequence[str],
        doc_id: str | None = None,
    ) -> IndexOutcome:
        resolved_doc_id = doc_id or result.document.doc_id
        document = result.document

        job = self.jobs.transition(job.job_id, JobState.CHUNKING)
        chunks = self.chunking.chunk_blocks(
            result.blocks,
            doc_id=resolved_doc_id,
            doc_title=doc_title,
            source=document.source,
            mime_type=document.mime_type,
        )
        if not chunks:
            raise IndexingError(
                f"No chunks were produced for {document.source or resolved_doc_id}."
            )

        job = self.jobs.transition(job.job_id, JobState.EMBEDDING)
        texts = [chunk.embed_text for chunk in chunks]
        dense_vectors = self.dense.embed_documents(texts)
        sparse_vectors = self.sparse.embed_documents(texts)
        if len(dense_vectors) != len(chunks) or len(sparse_vectors) != len(chunks):
            raise IndexingError(
                "Embedding backends returned a different number of vectors than chunks."
            )

        source_type = source_type_from_mime(document.mime_type)
        points = [
            build_vector_point(
                chunk,
                dense_vector,
                sparse_vector,
                source_type=source_type,
                tags=tags,
                created_at=document.created_at,
            )
            for chunk, dense_vector, sparse_vector in zip(
                chunks, dense_vectors, sparse_vectors, strict=True
            )
        ]

        job = self.jobs.transition(job.job_id, JobState.INDEXING)
        previous = self._previous_state(resolved_doc_id, document.source)
        deleted_existing = self._delete_stale_points(
            previous,
            doc_id=resolved_doc_id,
            sha256=document.sha256,
            point_count=len(points),
        )
        indexed_count = self.store.upsert_points(
            points,
            batch_size=self.settings.index_batch_size,
        )
        self.document_states.save(
            DocumentIndexState(
                doc_id=resolved_doc_id,
                source=document.source,
                sha256=document.sha256,
                point_count=indexed_count,
                updated_at=datetime.now(UTC),
            )
        )

        job = self.jobs.transition(job.job_id, JobState.DONE)
        return IndexOutcome(
            status="reindexed" if previous is not None else "indexed",
            job=job,
            doc_id=resolved_doc_id,
            sha256=document.sha256,
            chunk_count=len(chunks),
            indexed_count=indexed_count,
            deleted_existing=deleted_existing,
        )

    def _previous_state(
        self,
        doc_id: str,
        source: str,
    ) -> DocumentIndexState | None:
        current = self.document_states.get(doc_id)
        if current is not None:
            return current
        if source:
            by_source = self.document_states.get_by_source(source)
            if by_source is not None and by_source.doc_id != doc_id:
                return by_source
        return None

    def _delete_stale_points(
        self,
        previous: DocumentIndexState | None,
        *,
        doc_id: str,
        sha256: str,
        point_count: int,
    ) -> bool:
        """Delete old points before insert when identity or layout changed.

        A repeated upsert with the same content and point count is intentionally
        idempotent and does not delete first.  A changed hash, a changed point
        count, or a content-hash-derived id change for the same source triggers
        delete-then-insert so no stale vectors remain.
        """

        if previous is None:
            return False
        if (
            previous.doc_id == doc_id
            and previous.sha256 == sha256
            and previous.point_count == point_count
        ):
            return False
        self.store.delete_document(previous.doc_id)
        self.document_states.delete(previous.doc_id)
        return True

    def remove_document(self, doc_id: str) -> int:
        """Delete all points and tracking state for a document.

        Returns the number of points that matched before deletion.
        """

        removed = self.store.delete_document(doc_id)
        self.document_states.delete(doc_id)
        return removed

    def embed_query(self, query: str) -> tuple[list[float], SparseVectorData]:
        """Embed a query for retrieval, applying the BGE prefix only here."""

        return self.dense.embed_query(query), self.sparse.embed_query(query)

    def _fail_job(self, job: Job, exc: Exception) -> None:
        # Do not hide the original pipeline error if failure recording itself
        # cannot be persisted.
        with contextlib.suppress(Exception):
            self.jobs.transition(
                job.job_id,
                JobState.FAILED,
                error=f"{type(exc).__name__}: {exc}",
            )

    def close(self) -> None:
        if self._owns_ingestion:
            self.ingestion.close()
        for resource in (self.store, self.jobs, self.document_states):
            close = getattr(resource, "close", None)
            if callable(close):
                close()

    def __enter__(self) -> IndexingService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
