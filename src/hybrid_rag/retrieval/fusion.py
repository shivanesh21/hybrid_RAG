"""Hybrid result fusion, near-duplicate removal and optional MMR diversity."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from hybrid_rag.query.fusion import reciprocal_rank_fusion
from hybrid_rag.retrieval.models import (
    KEYWORD_LABEL,
    SEMANTIC_LABEL,
    RetrievalCandidate,
)

_WORD_RE = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class BranchHit:
    """Backend-independent view of one dense or sparse retrieval hit."""

    point_id: str
    score: float
    payload: dict[str, Any]


def labels_for(
    *,
    dense_rank: int | None,
    sparse_rank: int | None,
) -> list[str]:
    """Return labels in keyword-then-semantic order."""

    labels: list[str] = []
    if sparse_rank is not None:
        labels.append(KEYWORD_LABEL)
    if dense_rank is not None:
        labels.append(SEMANTIC_LABEL)
    return labels


def _as_str(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _as_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)


def _as_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_str_list(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item) for item in value]


def candidate_from_payload(
    *,
    point_id: str,
    payload: dict[str, Any],
) -> RetrievalCandidate:
    """Build the payload portion of a candidate from a Qdrant payload."""

    return RetrievalCandidate(
        point_id=point_id,
        text=_as_str(payload.get("text")),
        doc_id=_as_str(payload.get("doc_id")),
        doc_title=_as_str(payload.get("doc_title")),
        source=_as_optional_str(payload.get("source")),
        parent_id=_as_optional_str(payload.get("parent_id")),
        chunk_role=_as_optional_str(payload.get("chunk_role")),
        page_start=_as_optional_int(payload.get("page_start")),
        heading_path=_as_str_list(payload.get("heading_path")),
        source_type=_as_optional_str(payload.get("source_type")),
        tags=_as_str_list(payload.get("tags")),
        created_at=_as_optional_str(payload.get("created_at")),
        chunk_index=_as_optional_int(payload.get("chunk_index")),
        payload=dict(payload),
    )


def branch_hits_from_points(points: Sequence[Any]) -> list[BranchHit]:
    """Convert Qdrant ``ScoredPoint`` objects into unique branch hits."""

    hits: list[BranchHit] = []
    seen: set[str] = set()
    for point in points:
        point_id = str(getattr(point, "id", ""))
        if not point_id or point_id in seen:
            continue
        seen.add(point_id)
        payload = getattr(point, "payload", None)
        raw_score = getattr(point, "score", 0.0)
        hits.append(
            BranchHit(
                point_id=point_id,
                score=float(raw_score or 0.0),
                payload=dict(payload) if isinstance(payload, dict) else {},
            )
        )
    return hits


def rank_single_branch(
    hits: Sequence[BranchHit],
    *,
    branch: str,
) -> list[RetrievalCandidate]:
    """Turn one ranked branch into candidates (``dense_only``/``bm25_only``)."""

    if branch not in ("dense", "sparse"):
        raise ValueError("branch must be 'dense' or 'sparse'")
    unique: list[BranchHit] = []
    seen: set[str] = set()
    for hit in hits:
        if hit.point_id in seen:
            continue
        seen.add(hit.point_id)
        unique.append(hit)

    candidates: list[RetrievalCandidate] = []
    for rank, hit in enumerate(unique, start=1):
        dense_rank = rank if branch == "dense" else None
        sparse_rank = rank if branch == "sparse" else None
        candidate = candidate_from_payload(
            point_id=hit.point_id,
            payload=hit.payload,
        )
        candidate.dense_score = hit.score if branch == "dense" else None
        candidate.sparse_score = hit.score if branch == "sparse" else None
        candidate.dense_rank = dense_rank
        candidate.sparse_rank = sparse_rank
        candidate.fused_score = hit.score
        candidate.labels = labels_for(dense_rank=dense_rank, sparse_rank=sparse_rank)
        candidates.append(candidate)
    return candidates


def annotate_fused_hits(
    *,
    fused_points: Sequence[Any],
    dense_hits: Sequence[BranchHit],
    sparse_hits: Sequence[BranchHit],
) -> list[RetrievalCandidate]:
    """Attach branch ranks/scores/labels to server-side fused points."""

    dense_by_id = {hit.point_id: (rank, hit) for rank, hit in enumerate(dense_hits, start=1)}
    sparse_by_id = {hit.point_id: (rank, hit) for rank, hit in enumerate(sparse_hits, start=1)}

    candidates: list[RetrievalCandidate] = []
    for point in fused_points:
        point_id = str(getattr(point, "id", ""))
        payload = getattr(point, "payload", None)
        candidate = candidate_from_payload(
            point_id=point_id,
            payload=dict(payload) if isinstance(payload, dict) else {},
        )
        dense_entry = dense_by_id.get(point_id)
        sparse_entry = sparse_by_id.get(point_id)
        if dense_entry is not None:
            candidate.dense_rank, dense_hit = dense_entry
            candidate.dense_score = dense_hit.score
        if sparse_entry is not None:
            candidate.sparse_rank, sparse_hit = sparse_entry
            candidate.sparse_score = sparse_hit.score
        candidate.fused_score = float(getattr(point, "score", 0.0) or 0.0)
        candidate.labels = labels_for(
            dense_rank=candidate.dense_rank,
            sparse_rank=candidate.sparse_rank,
        )
        candidates.append(candidate)
    return candidates


def fuse_hybrid_hits(
    dense_hits: Sequence[BranchHit],
    sparse_hits: Sequence[BranchHit],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[RetrievalCandidate]:
    """Fuse dense and sparse ranked lists with RRF in Python.

    ``weights`` supplies the weighted-RRF variant (for example ``[0.6, 0.4]``
    for dense and sparse).  Every candidate receives both branch ranks where
    present and a combined label such as ``"keyword + semantic"``.
    """

    dense_by_id = {hit.point_id: (rank, hit) for rank, hit in enumerate(dense_hits, start=1)}
    sparse_by_id = {hit.point_id: (rank, hit) for rank, hit in enumerate(sparse_hits, start=1)}

    fused = reciprocal_rank_fusion(
        [list(dense_hits), list(sparse_hits)],
        k=k,
        weights=weights,
        key=lambda hit: hit.point_id,
    )

    candidates: list[RetrievalCandidate] = []
    for result in fused:
        hit = result.item
        dense_entry = dense_by_id.get(hit.point_id)
        sparse_entry = sparse_by_id.get(hit.point_id)
        source_hit = dense_entry[1] if dense_entry is not None else hit
        candidate = candidate_from_payload(
            point_id=source_hit.point_id,
            payload=source_hit.payload,
        )
        if dense_entry is not None:
            candidate.dense_rank = dense_entry[0]
            candidate.dense_score = dense_entry[1].score
        if sparse_entry is not None:
            candidate.sparse_rank = sparse_entry[0]
            candidate.sparse_score = sparse_entry[1].score
        candidate.fused_score = result.score
        candidate.labels = labels_for(
            dense_rank=candidate.dense_rank,
            sparse_rank=candidate.sparse_rank,
        )
        candidates.append(candidate)
    return candidates


def _tokens(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.casefold()))


def text_overlap(first: str, second: str) -> float:
    """Token Jaccard overlap in ``[0, 1]``; empty texts have zero overlap."""

    first_tokens = _tokens(first)
    second_tokens = _tokens(second)
    if not first_tokens or not second_tokens:
        return 0.0
    union = first_tokens | second_tokens
    if not union:
        return 0.0
    return len(first_tokens & second_tokens) / len(union)


def deduplicate_candidates(
    candidates: Sequence[RetrievalCandidate],
    *,
    threshold: float = 0.8,
) -> tuple[list[RetrievalCandidate], int]:
    """Drop near-identical chunks from the same document.

    A candidate is considered a near-duplicate when it repeats the same point
    id or shares the same non-empty ``doc_id`` and at least ``threshold``
    token Jaccard overlap with an already-kept candidate.  The higher-ranked
    candidate is always kept.
    """

    kept: list[RetrievalCandidate] = []
    removed = 0
    for candidate in candidates:
        duplicate = False
        for existing in kept:
            if existing.point_id == candidate.point_id:
                duplicate = True
                break
            if (
                existing.doc_id
                and existing.doc_id == candidate.doc_id
                and text_overlap(existing.text, candidate.text) >= threshold
            ):
                duplicate = True
                break
        if duplicate:
            removed += 1
            continue
        kept.append(candidate)
    return kept, removed


def mmr_reorder(
    candidates: Sequence[RetrievalCandidate],
    *,
    lambda_: float = 0.7,
) -> list[RetrievalCandidate]:
    """Greedily reorder candidates for maximal marginal relevance.

    Relevance is the min-max normalized fused score and similarity is token
    Jaccard overlap, making MMR deterministic and independent of any extra
    vector fetch.
    """

    remaining = list(candidates)
    if len(remaining) <= 1:
        return remaining
    lambda_value = min(1.0, max(0.0, float(lambda_)))
    scores = [candidate.fused_score for candidate in remaining]
    min_score = min(scores)
    max_score = max(scores)
    span = max_score - min_score
    relevance = [
        (score - min_score) / span if span > 0.0 else 1.0 - index / len(remaining)
        for index, score in enumerate(scores)
    ]
    token_sets = [_tokens(candidate.text) for candidate in remaining]

    def _similarity(first: set[str], second: set[str]) -> float:
        if not first or not second:
            return 0.0
        union = first | second
        return len(first & second) / len(union) if union else 0.0

    selected: list[int] = []
    selected_tokens: list[set[str]] = []
    available = list(range(len(remaining)))
    while available:
        best_index = available[0]
        best_value = float("-inf")
        for index in available:
            max_similarity = 0.0
            for chosen_tokens in selected_tokens:
                max_similarity = max(
                    max_similarity,
                    _similarity(token_sets[index], chosen_tokens),
                )
            value = lambda_value * relevance[index] - (1.0 - lambda_value) * max_similarity
            if value > best_value:
                best_value = value
                best_index = index
        selected.append(best_index)
        selected_tokens.append(token_sets[best_index])
        available.remove(best_index)
    return [remaining[index] for index in selected]
