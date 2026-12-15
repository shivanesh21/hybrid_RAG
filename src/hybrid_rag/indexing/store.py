"""Qdrant collection management and hybrid point storage.

One collection holds both representations of every chunk:

* a named dense vector (``dense`` by default, 768 dimensions, cosine);
* a named sparse vector (``bm25`` by default) with the ``IDF`` modifier so
  Qdrant computes inverse document frequency at query time.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from hybrid_rag.indexing.config import IndexingSettings
from hybrid_rag.indexing.errors import IndexingError
from hybrid_rag.indexing.points import VectorPoint
from hybrid_rag.indexing.retry import retry_call

# Payload fields that receive a Qdrant payload index.
_PAYLOAD_INDEXES: dict[str, str] = {
    "doc_id": "keyword",
    "source_type": "keyword",
    "tags": "keyword",
    "created_at": "datetime",
}


@runtime_checkable
class VectorStore(Protocol):
    """Persistence interface used by :class:`IndexingService`."""

    def upsert_points(
        self,
        points: Sequence[VectorPoint],
        *,
        batch_size: int | None = None,
        on_retry: Callable[[int, float, Exception], None] | None = None,
    ) -> int: ...

    def delete_document(
        self,
        doc_id: str,
        *,
        on_retry: Callable[[int, float, Exception], None] | None = None,
    ) -> int: ...

    def count_document(self, doc_id: str) -> int: ...

    def close(self) -> None: ...


class QdrantVectorStore:
    """Thin, retrying wrapper around a Qdrant collection.

    ``client`` can be injected for tests.  Otherwise a real
    :class:`qdrant_client.QdrantClient` is created lazily from the configured
    URL and API key.
    """

    def __init__(
        self,
        settings: IndexingSettings | None = None,
        *,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or IndexingSettings()
        self._client = client
        self._owns_client = client is None
        self._ready = False
        self._setup_lock = threading.Lock()

    @property
    def client(self) -> Any:
        """Return the Qdrant client, creating it on first use."""

        if self._client is None:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key,
                timeout=int(self.settings.qdrant_timeout_seconds),
            )
        return self._client

    def ensure_collection(self) -> None:
        """Create the collection and payload indexes exactly once per process."""

        if self._ready:
            return
        with self._setup_lock:
            if self._ready:
                return
            if self.client.collection_exists(self.settings.collection_name):
                self._validate_collection()
            else:
                self._create_collection()
            self._ensure_payload_indexes()
            self._ready = True

    def _create_collection(self) -> None:
        from qdrant_client import models

        self.client.create_collection(
            collection_name=self.settings.collection_name,
            vectors_config={
                self.settings.dense_vector_name: models.VectorParams(
                    size=self.settings.vector_size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                self.settings.sparse_vector_name: models.SparseVectorParams(
                    modifier=models.Modifier.IDF
                )
            },
        )

    def _validate_collection(self) -> None:
        from qdrant_client import models

        info = self.client.get_collection(self.settings.collection_name)
        vectors = info.config.params.vectors
        if not isinstance(vectors, dict):
            raise IndexingError(
                "Existing Qdrant collection has an unnamed dense vector; "
                "expected a named vector called "
                f"{self.settings.dense_vector_name!r}."
            )
        dense = vectors.get(self.settings.dense_vector_name)
        if dense is None:
            raise IndexingError(
                f"Existing Qdrant collection is missing the "
                f"{self.settings.dense_vector_name!r} dense vector."
            )
        if dense.size != self.settings.vector_size:
            raise IndexingError(
                f"Existing dense vector size is {dense.size}, expected "
                f"{self.settings.vector_size}."
            )
        if dense.distance != models.Distance.COSINE:
            raise IndexingError("Existing dense vector must use cosine distance.")

        sparse_vectors = info.config.params.sparse_vectors or {}
        sparse = sparse_vectors.get(self.settings.sparse_vector_name)
        if sparse is None:
            raise IndexingError(
                f"Existing Qdrant collection is missing the "
                f"{self.settings.sparse_vector_name!r} sparse vector."
            )
        if sparse.modifier != models.Modifier.IDF:
            raise IndexingError("Existing sparse vector must use the IDF modifier.")

    def _ensure_payload_indexes(self) -> None:
        from qdrant_client import models

        info = self.client.get_collection(self.settings.collection_name)
        existing = set((info.payload_schema or {}).keys())
        for field_name, schema_name in _PAYLOAD_INDEXES.items():
            if field_name in existing:
                continue
            schema = getattr(models.PayloadSchemaType, schema_name.upper())
            self.client.create_payload_index(
                collection_name=self.settings.collection_name,
                field_name=field_name,
                field_schema=schema,
                wait=True,
            )

    def upsert_points(
        self,
        points: Sequence[VectorPoint],
        *,
        batch_size: int | None = None,
        on_retry: Callable[[int, float, Exception], None] | None = None,
    ) -> int:
        """Upsert points in batches, retrying transient Qdrant failures."""

        if not points:
            return 0
        self.ensure_collection()
        size = batch_size or self.settings.index_batch_size
        if size < 1:
            raise ValueError("batch_size must be at least 1")

        total = 0
        for start in range(0, len(points), size):
            batch = list(points[start : start + size])
            qdrant_points = [self._to_point(point) for point in batch]

            def _upsert(batch_points: list[Any] = qdrant_points) -> Any:
                return self.client.upsert(
                    collection_name=self.settings.collection_name,
                    points=batch_points,
                    wait=True,
                )

            retry_call(
                _upsert,
                attempts=self.settings.max_attempts,
                base_delay=self.settings.retry_base_delay,
                max_delay=self.settings.retry_max_delay,
                on_retry=on_retry,
            )
            total += len(batch)
        return total

    def delete_document(
        self,
        doc_id: str,
        *,
        on_retry: Callable[[int, float, Exception], None] | None = None,
    ) -> int:
        """Delete every point whose payload ``doc_id`` matches.

        Returns the number of points that matched before deletion.
        """

        self.ensure_collection()
        count = self.count_document(doc_id)

        def _delete() -> Any:
            from qdrant_client import models

            selector = models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchValue(value=doc_id),
                        )
                    ]
                )
            )
            return self.client.delete(
                collection_name=self.settings.collection_name,
                points_selector=selector,
                wait=True,
            )

        retry_call(
            _delete,
            attempts=self.settings.max_attempts,
            base_delay=self.settings.retry_base_delay,
            max_delay=self.settings.retry_max_delay,
            on_retry=on_retry,
        )
        return count

    def count_document(self, doc_id: str) -> int:
        """Return the exact number of indexed points for ``doc_id``."""

        from qdrant_client import models

        result = self.client.count(
            collection_name=self.settings.collection_name,
            count_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=doc_id),
                    )
                ]
            ),
            exact=True,
        )
        return int(result.count)

    def _to_point(self, point: VectorPoint) -> Any:
        from qdrant_client import models

        return models.PointStruct(
            id=point.point_id,
            vector={
                self.settings.dense_vector_name: point.dense,
                self.settings.sparse_vector_name: models.SparseVector(
                    indices=point.sparse.indices,
                    values=point.sparse.values,
                ),
            },
            payload=point.payload,
        )

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            close = getattr(self._client, "close", None)
            if callable(close):
                close()
        self._client = None
        self._ready = False

    def __enter__(self) -> QdrantVectorStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
