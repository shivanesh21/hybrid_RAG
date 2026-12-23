from __future__ import annotations

from types import SimpleNamespace

import pytest

from hybrid_rag.retrieval import (
    BranchHit,
    RetrievalCandidate,
    annotate_fused_hits,
    deduplicate_candidates,
    fuse_hybrid_hits,
    mmr_reorder,
    rank_single_branch,
    text_overlap,
)
from hybrid_rag.retrieval.fusion import branch_hits_from_points


def hit(point_id: str, score: float, text: str | None = None, doc_id: str = "doc") -> BranchHit:
    return BranchHit(
        point_id=point_id,
        score=score,
        payload={
            "text": text or f"text for {point_id}",
            "doc_id": doc_id,
            "doc_title": f"Title {doc_id}",
            "chunk_index": 1,
            "tags": ["tag"],
        },
    )


def candidate(
    point_id: str,
    score: float,
    *,
    text: str | None = None,
    doc_id: str = "doc",
) -> RetrievalCandidate:
    return RetrievalCandidate(
        point_id=point_id,
        text=text or f"text for {point_id}",
        doc_id=doc_id,
        fused_score=score,
    )


def test_fuse_hybrid_hits_rrf_ranks_scores_and_labels() -> None:
    dense = [hit("d1", 0.9), hit("d2", 0.8), hit("d3", 0.7)]
    sparse = [hit("d2", 0.5), hit("d4", 0.4), hit("d1", 0.3)]

    fused = fuse_hybrid_hits(dense, sparse, k=60)

    assert [item.point_id for item in fused] == ["d2", "d1", "d4", "d3"]
    by_id = {item.point_id: item for item in fused}

    assert by_id["d2"].dense_rank == 2
    assert by_id["d2"].sparse_rank == 1
    assert by_id["d2"].dense_score == pytest.approx(0.8)
    assert by_id["d2"].sparse_score == pytest.approx(0.5)
    assert by_id["d2"].fused_score == pytest.approx(1 / 62 + 1 / 61)
    assert by_id["d2"].labels == ["keyword", "semantic"]
    assert by_id["d2"].match_label == "keyword + semantic"
    assert by_id["d2"].doc_id == "doc"
    assert by_id["d2"].doc_title == "Title doc"

    assert by_id["d1"].dense_rank == 1
    assert by_id["d1"].sparse_rank == 3
    assert by_id["d1"].fused_score == pytest.approx(1 / 61 + 1 / 63)
    assert by_id["d1"].labels == ["keyword", "semantic"]

    assert by_id["d4"].dense_rank is None
    assert by_id["d4"].sparse_rank == 2
    assert by_id["d4"].sparse_score == pytest.approx(0.4)
    assert by_id["d4"].labels == ["keyword"]
    assert by_id["d4"].match_label == "keyword"

    assert by_id["d3"].dense_rank == 3
    assert by_id["d3"].sparse_rank is None
    assert by_id["d3"].labels == ["semantic"]
    assert by_id["d3"].match_label == "semantic"


def test_weighted_rrf_uses_dense_sparse_weights() -> None:
    dense = [hit("a", 0.9), hit("b", 0.8)]
    sparse = [hit("a", 0.5), hit("b", 0.7)]

    fused = fuse_hybrid_hits(dense, sparse, k=0, weights=[0.6, 0.4])
    by_id = {item.point_id: item for item in fused}
    # a: dense rank 1, sparse rank 1; b: dense rank 2, sparse rank 2.
    # Add a third item that exists only in sparse and can outrank with weight.
    assert by_id["a"].fused_score == pytest.approx(0.6 / 1 + 0.4 / 1)
    assert by_id["b"].fused_score == pytest.approx(0.6 / 2 + 0.4 / 2)

    dense2 = [hit("d1", 0.9), hit("d2", 0.8)]
    sparse2 = [hit("s1", 0.7), hit("d2", 0.6)]
    weighted = fuse_hybrid_hits(dense2, sparse2, k=60, weights=[0.6, 0.4])
    by_id2 = {item.point_id: item for item in weighted}
    assert by_id2["d1"].fused_score == pytest.approx(0.6 / 61)
    assert by_id2["s1"].fused_score == pytest.approx(0.4 / 61)
    assert by_id2["d2"].fused_score == pytest.approx(0.6 / 62 + 0.4 / 62)
    assert [item.point_id for item in weighted][:2] == ["d2", "d1"]


def test_fuse_handles_empty_branches() -> None:
    dense = [hit("d1", 0.9)]
    assert [c.point_id for c in fuse_hybrid_hits(dense, [], k=60)] == ["d1"]
    assert fuse_hybrid_hits([], [], k=60) == []
    fused = fuse_hybrid_hits([], [hit("s1", 0.5)], k=60)
    assert fused[0].labels == ["keyword"]


def test_rank_single_branch_dense_and_sparse() -> None:
    hits = [hit("a", 0.9), hit("b", 0.8), hit("a", 0.1)]
    dense = rank_single_branch(hits, branch="dense")
    assert [c.point_id for c in dense] == ["a", "b"]
    assert dense[0].dense_rank == 1
    assert dense[0].dense_score == pytest.approx(0.9)
    assert dense[0].sparse_rank is None
    assert dense[0].sparse_score is None
    assert dense[0].fused_score == pytest.approx(0.9)
    assert dense[0].labels == ["semantic"]

    sparse = rank_single_branch(hits, branch="sparse")
    assert sparse[0].sparse_rank == 1
    assert sparse[0].dense_rank is None
    assert sparse[0].labels == ["keyword"]

    with pytest.raises(ValueError, match="branch"):
        rank_single_branch(hits, branch="other")


def test_branch_hits_from_points_skips_duplicates_and_bad_payloads() -> None:
    points = [
        SimpleNamespace(id="p1", score=0.5, payload={"text": "one"}),
        SimpleNamespace(id="p1", score=0.4, payload={"text": "duplicate"}),
        SimpleNamespace(id="p2", score=None, payload=None),
    ]
    hits = branch_hits_from_points(points)
    assert [h.point_id for h in hits] == ["p1", "p2"]
    assert hits[0].score == pytest.approx(0.5)
    assert hits[0].payload == {"text": "one"}
    assert hits[1].score == 0.0
    assert hits[1].payload == {}


def test_annotate_fused_hits_attaches_branch_ranks_labels_and_scores() -> None:
    fused_points = [
        SimpleNamespace(id="b", score=0.032, payload={"text": "b", "doc_id": "d"}),
        SimpleNamespace(id="a", score=0.016, payload={"text": "a", "doc_id": "d"}),
        SimpleNamespace(id="c", score=0.015, payload={"text": "c", "doc_id": "d"}),
    ]
    dense = [hit("a", 0.9), hit("b", 0.8)]
    sparse = [hit("b", 0.7), hit("c", 0.6)]

    candidates = annotate_fused_hits(
        fused_points=fused_points,
        dense_hits=dense,
        sparse_hits=sparse,
    )
    by_id = {item.point_id: item for item in candidates}
    assert [item.point_id for item in candidates] == ["b", "a", "c"]
    assert by_id["b"].dense_rank == 2
    assert by_id["b"].sparse_rank == 1
    assert by_id["b"].dense_score == pytest.approx(0.8)
    assert by_id["b"].sparse_score == pytest.approx(0.7)
    assert by_id["b"].fused_score == pytest.approx(0.032)
    assert by_id["b"].labels == ["keyword", "semantic"]
    assert by_id["a"].labels == ["semantic"]
    assert by_id["c"].labels == ["keyword"]
    assert by_id["a"].dense_rank == 1
    assert by_id["c"].sparse_rank == 2


def test_text_overlap_and_deduplicate_same_document_only() -> None:
    assert text_overlap("alpha beta gamma", "alpha beta gamma") == 1.0
    assert text_overlap("alpha beta gamma", "alpha beta gamma delta") == pytest.approx(0.75)
    assert text_overlap("", "alpha") == 0.0
    assert text_overlap("alpha", "") == 0.0

    candidates = [
        candidate("p1", 0.03, text="alpha beta gamma delta", doc_id="doc1"),
        candidate("p2", 0.02, text="alpha beta gamma delta", doc_id="doc1"),
        candidate("p3", 0.01, text="alpha beta gamma delta", doc_id="doc2"),
        candidate("p4", 0.005, text="completely different text", doc_id="doc1"),
        candidate("p1", 0.004, text="alpha beta gamma delta", doc_id="doc1"),
    ]
    kept, removed = deduplicate_candidates(candidates, threshold=0.8)
    assert [item.point_id for item in kept] == ["p1", "p3", "p4"]
    assert removed == 2


def test_deduplicate_threshold_controls_overlap() -> None:
    candidates = [
        candidate("p1", 0.03, text="alpha beta gamma delta", doc_id="doc1"),
        candidate("p2", 0.02, text="alpha beta gamma epsilon", doc_id="doc1"),
    ]
    # Jaccard is 3/5 = 0.6.
    kept_low, removed_low = deduplicate_candidates(candidates, threshold=0.5)
    assert removed_low == 1 and len(kept_low) == 1
    kept_high, removed_high = deduplicate_candidates(candidates, threshold=0.7)
    assert removed_high == 0 and len(kept_high) == 2


def test_mmr_reorders_for_diversity() -> None:
    candidates = [
        candidate("a", 0.030, text="alpha beta gamma", doc_id="doc1"),
        candidate("b", 0.029, text="alpha beta gamma delta", doc_id="doc1"),
        candidate("c", 0.028, text="quantum physics", doc_id="doc2"),
    ]
    reordered = mmr_reorder(candidates, lambda_=0.5)
    assert [item.point_id for item in reordered] == ["a", "c", "b"]


def test_mmr_handles_single_empty_and_lambda_extremes() -> None:
    candidates = [
        candidate("a", 0.03, text="alpha beta"),
        candidate("b", 0.02, text="alpha beta"),
        candidate("c", 0.01, text="gamma delta"),
    ]
    assert mmr_reorder([], lambda_=0.7) == []
    assert [c.point_id for c in mmr_reorder([candidates[0]], lambda_=0.7)] == ["a"]
    relevance_order = mmr_reorder(candidates, lambda_=1.0)
    assert [item.point_id for item in relevance_order] == ["a", "b", "c"]
    # With zero relevance weight, the most different item follows the first.
    diverse = mmr_reorder(candidates, lambda_=0.0)
    assert [item.point_id for item in diverse] == ["a", "c", "b"]
