"""Parent-section loading for parent-child chunk replacement."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from hybrid_rag.retrieval.fusion import candidate_from_payload
from hybrid_rag.retrieval.models import RetrievalCandidate


@runtime_checkable
class ParentLoader(Protocol):
    """Loader that resolves parent chunk ids to their indexed chunks."""

    def load_parents(
        self,
        parent_ids: Sequence[str],
    ) -> Mapping[str, RetrievalCandidate]: ...


class QdrantParentLoader:
    """Fetch parent chunks by point id from the Module 3 Qdrant collection."""

    def __init__(self, client: Any, collection_name: str = "docs") -> None:
        self.client = client
        self.collection_name = collection_name

    def load_parents(
        self,
        parent_ids: Sequence[str],
    ) -> Mapping[str, RetrievalCandidate]:
        ids: list[str] = []
        seen: set[str] = set()
        for parent_id in parent_ids:
            value = str(parent_id)
            if value and value not in seen:
                seen.add(value)
                ids.append(value)
        if not ids:
            return {}

        from hybrid_rag.indexing.points import point_id_for_chunk

        point_to_parent = {point_id_for_chunk(parent_id): parent_id for parent_id in ids}
        records = self.client.retrieve(
            collection_name=self.collection_name,
            ids=list(point_to_parent),
            with_payload=True,
            with_vectors=False,
        )
        loaded: dict[str, RetrievalCandidate] = {}
        for record in records:
            record_id = str(getattr(record, "id", ""))
            payload = getattr(record, "payload", None)
            if not record_id or not isinstance(payload, dict):
                continue
            parent_id = point_to_parent.get(record_id, record_id)
            loaded[parent_id] = candidate_from_payload(
                point_id=record_id,
                payload=dict(payload),
            )
        return loaded
