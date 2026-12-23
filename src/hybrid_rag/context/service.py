"""Module 7 context assembly.

Builds a token-budgeted, cited context window from ranked chunks.  Child chunks
can be replaced by their parent sections when parent-child chunking was used,
passages can keep relevance order or be regrouped by document and page, and each
included passage gets a stable ``[n]`` citation tag plus a ``citation_map``
entry.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from hybrid_rag.chunking.tokenization import count_tokens
from hybrid_rag.context.config import ContextSettings, load_context_settings
from hybrid_rag.context.formatting import (
    heading_text,
    make_snippet,
    render_passage,
    source_filename,
)
from hybrid_rag.context.models import AssembledContext, CitationEntry, ContextPassage
from hybrid_rag.context.parent import ParentLoader, QdrantParentLoader
from hybrid_rag.indexing.config import IndexingSettings, load_indexing_settings
from hybrid_rag.reranking.models import RerankResult
from hybrid_rag.retrieval.models import RetrievalCandidate, RetrievalResult

OrderMode = Literal["relevance", "document_page"]


@dataclass(slots=True)
class _PreparedPassage:
    candidate: RetrievalCandidate
    relevance_rank: int
    relevance_score: float | None
    replaced_child_ids: list[str] = field(default_factory=list)


class ContextAssemblyService:
    """Assemble a citation-tagged context window from ranked retrieval chunks."""

    def __init__(
        self,
        settings: ContextSettings | None = None,
        *,
        indexing_settings: IndexingSettings | None = None,
        config_path: str | Path | None = None,
        parent_loader: ParentLoader | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or load_context_settings(config_path)
        self._config_path = config_path
        self._indexing_settings = indexing_settings
        self.parent_loader = parent_loader
        self._client = client
        self._owns_client = client is None

    @property
    def indexing_settings(self) -> IndexingSettings:
        if self._indexing_settings is None:
            self._indexing_settings = load_indexing_settings(self._config_path)
        return self._indexing_settings

    @property
    def client(self) -> Any:
        """Return the Qdrant client, creating it lazily on first use."""

        if self._client is None:
            from qdrant_client import QdrantClient

            indexing = self.indexing_settings
            self._client = QdrantClient(
                url=indexing.qdrant_url,
                api_key=indexing.qdrant_api_key,
                timeout=int(indexing.qdrant_timeout_seconds),
            )
        return self._client

    def _loader(self) -> ParentLoader:
        if self.parent_loader is None:
            self.parent_loader = QdrantParentLoader(
                self.client,
                collection_name=self.indexing_settings.collection_name,
            )
        return self.parent_loader

    def assemble(
        self,
        query: str,
        candidates: Sequence[RetrievalCandidate],
        *,
        token_budget: int | None = None,
        order_mode: OrderMode | None = None,
        scores: Sequence[float] | None = None,
        low_confidence: bool | None = None,
    ) -> AssembledContext:
        """Assemble cited passages from ranked candidates.

        ``candidates`` must already be ordered best-first.  ``scores`` optionally
        supplies per-candidate relevance scores (for example rerank scores).
        """

        budget = self.settings.token_budget if token_budget is None else token_budget
        if budget < 1:
            raise ValueError("token_budget must be at least 1")
        mode: OrderMode = order_mode or self.settings.order_mode
        if mode not in ("relevance", "document_page"):
            raise ValueError("order_mode must be 'relevance' or 'document_page'")

        warnings: list[str] = []
        deduplicated = 0

        ranked = list(candidates)
        if scores is not None and len(scores) != len(ranked):
            raise ValueError("scores must have the same length as candidates")

        # Keep the first occurrence of each chunk id.
        unique_ranked: list[tuple[int, RetrievalCandidate, float | None]] = []
        seen_chunk_ids: set[str] = set()
        for position, candidate in enumerate(ranked):
            chunk_key = candidate.point_id
            if chunk_key in seen_chunk_ids:
                deduplicated += 1
                continue
            seen_chunk_ids.add(chunk_key)
            candidate_score = (
                float(scores[position])
                if scores is not None and scores[position] is not None
                else candidate.fused_score
            )
            unique_ranked.append((position + 1, candidate, candidate_score))

        prepared: list[_PreparedPassage] = []
        parent_replacements = 0

        if self.settings.use_parent_child:
            parents_loaded, parent_warning = self._load_parents(unique_ranked)
            if parent_warning:
                warnings.append(parent_warning)

            seen_effective_ids: set[str] = set()
            child_groups: dict[str, list[str]] = {}
            for _rank, candidate, _score in unique_ranked:
                if candidate.parent_id:
                    child_groups.setdefault(candidate.parent_id, []).append(candidate.point_id)

            for relevance_rank, candidate, relevance_score in unique_ranked:
                parent_id = candidate.parent_id
                effective = candidate
                replaced: list[str] = []
                if parent_id:
                    parent = parents_loaded.get(parent_id)
                    if parent is not None:
                        effective = _with_child_fallback(parent, candidate)
                        replaced = list(child_groups.get(parent_id) or [candidate.point_id])
                        parent_replacements += 1
                    elif candidate.point_id not in parents_loaded:
                        warnings.append(
                            f"Parent chunk {parent_id} was not found; keeping child "
                            f"{candidate.point_id}."
                        )

                effective_id = effective.point_id
                if effective_id in seen_effective_ids:
                    deduplicated += 1
                    continue
                seen_effective_ids.add(effective_id)

                prepared.append(
                    _PreparedPassage(
                        candidate=effective,
                        relevance_rank=relevance_rank,
                        relevance_score=relevance_score,
                        replaced_child_ids=replaced,
                    )
                )
        else:
            for relevance_rank, candidate, relevance_score in unique_ranked:
                prepared.append(
                    _PreparedPassage(
                        candidate=candidate,
                        relevance_rank=relevance_rank,
                        relevance_score=relevance_score,
                    )
                )

        ordered = _order_prepared(prepared, mode)

        passages: list[ContextPassage] = []
        citation_map: dict[str, CitationEntry] = {}
        rendered_parts: list[str] = []
        used_tokens = 0
        dropped_for_budget = 0
        citation_number = 0

        for item in ordered:
            if used_tokens >= budget:
                dropped_for_budget += 1
                continue

            candidate = item.candidate
            tag = f"[{citation_number + 1}]"
            filename = source_filename(
                candidate.source,
                fallback_title=candidate.doc_title,
                fallback_id=candidate.doc_id or candidate.point_id,
            )
            heading = heading_text(candidate.heading_path)
            rendered = render_passage(
                tag=tag,
                filename=filename,
                page=candidate.page_start,
                heading=heading,
                text=candidate.text,
            )
            tokens = count_tokens(rendered)
            if used_tokens + tokens > budget:
                dropped_for_budget += 1
                continue

            citation_number += 1
            used_tokens += tokens
            rendered_parts.append(rendered)
            passages.append(
                ContextPassage(
                    tag=tag,
                    citation_number=citation_number,
                    chunk_id=candidate.point_id,
                    point_id=candidate.point_id,
                    doc_id=candidate.doc_id,
                    doc_title=candidate.doc_title,
                    source=candidate.source or "",
                    source_filename=filename,
                    page=candidate.page_start,
                    heading_path=list(candidate.heading_path),
                    heading=heading,
                    text=candidate.text,
                    rendered=rendered,
                    token_count=tokens,
                    relevance_rank=item.relevance_rank,
                    relevance_score=item.relevance_score,
                    replaced_child_ids=list(item.replaced_child_ids),
                )
            )
            citation_map[tag] = CitationEntry(
                tag=tag,
                chunk_id=candidate.point_id,
                doc_id=candidate.doc_id,
                page=candidate.page_start,
                snippet=make_snippet(candidate.text, self.settings.snippet_chars),
                source_filename=filename,
                heading=heading,
            )

        return AssembledContext(
            query=query,
            context_text="\n\n".join(rendered_parts),
            passages=passages,
            citation_map=citation_map,
            used_tokens=used_tokens,
            token_budget=budget,
            remaining_tokens=max(0, budget - used_tokens),
            order_mode=mode,
            parent_expansion=self.settings.use_parent_child,
            parent_replacements=parent_replacements,
            deduplicated=deduplicated,
            dropped_for_budget=dropped_for_budget,
            low_confidence=low_confidence,
            warnings=warnings,
        )

    def assemble_retrieval(
        self,
        retrieval: RetrievalResult,
        *,
        token_budget: int | None = None,
        order_mode: OrderMode | None = None,
    ) -> AssembledContext:
        """Assemble context from a :class:`RetrievalResult`."""

        return self.assemble(
            retrieval.query,
            retrieval.candidates,
            token_budget=token_budget,
            order_mode=order_mode,
        )

    def assemble_reranked(
        self,
        reranked: RerankResult,
        *,
        token_budget: int | None = None,
        order_mode: OrderMode | None = None,
    ) -> AssembledContext:
        """Assemble context from a :class:`RerankResult` in reranked order."""

        candidates = [hit.candidate for hit in reranked.results]
        scores = [hit.rerank_score for hit in reranked.results]
        return self.assemble(
            reranked.query,
            candidates,
            token_budget=token_budget,
            order_mode=order_mode,
            scores=scores,
            low_confidence=reranked.low_confidence,
        )

    def _load_parents(
        self,
        ranked: Sequence[tuple[int, RetrievalCandidate, float | None]],
    ) -> tuple[Mapping[str, RetrievalCandidate], str | None]:
        needed: list[str] = []
        seen: set[str] = set()
        for _rank, candidate, _score in ranked:
            parent_id = candidate.parent_id
            if parent_id and parent_id not in seen:
                seen.add(parent_id)
                needed.append(parent_id)
        if not needed:
            return {}, None
        try:
            return self._loader().load_parents(needed), None
        except Exception as exc:  # keep child chunks on loader failure
            return {}, f"Parent loading failed; keeping child chunks: {exc}"

    def close(self) -> None:
        """Close the owned Qdrant client, if one was created."""

        if self._client is not None and self._owns_client:
            self._client.close()
            self._client = None

    def __enter__(self) -> ContextAssemblyService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _with_child_fallback(
    parent: RetrievalCandidate,
    child: RetrievalCandidate,
) -> RetrievalCandidate:
    """Use the parent chunk, filling missing source metadata from the child."""

    updates: dict[str, Any] = {}
    if not parent.source and child.source:
        updates["source"] = child.source
    if not parent.doc_title and child.doc_title:
        updates["doc_title"] = child.doc_title
    if not parent.doc_id and child.doc_id:
        updates["doc_id"] = child.doc_id
    if not updates:
        return parent
    return parent.model_copy(update=updates)


def _order_prepared(
    prepared: Sequence[_PreparedPassage],
    mode: OrderMode,
) -> list[_PreparedPassage]:
    if mode == "relevance":
        return sorted(prepared, key=lambda item: item.relevance_rank)

    best_rank_by_doc: dict[str, int] = {}
    for item in prepared:
        doc_key = item.candidate.doc_id or item.candidate.point_id
        current = best_rank_by_doc.get(doc_key)
        if current is None or item.relevance_rank < current:
            best_rank_by_doc[doc_key] = item.relevance_rank

    return sorted(
        prepared,
        key=lambda item: (
            best_rank_by_doc[item.candidate.doc_id or item.candidate.point_id],
            item.candidate.page_start if item.candidate.page_start is not None else 10**9,
            item.relevance_rank,
        ),
    )
