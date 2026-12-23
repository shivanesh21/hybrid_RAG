from __future__ import annotations

import pytest

from hybrid_rag.query import FusedResult, reciprocal_rank_fusion


def test_rrf_merges_result_lists() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
    assert [result.item for result in fused] == ["b", "a", "c"]
    by_item = {result.item: result for result in fused}
    assert by_item["b"].ranks == (2, 1)
    assert by_item["a"].ranks == (1, None)
    assert by_item["c"].ranks == (None, 2)
    assert by_item["b"].score == pytest.approx(1 / 62 + 1 / 61)
    assert by_item["a"].score == pytest.approx(1 / 61)
    assert by_item["c"].score == pytest.approx(1 / 62)


def test_rrf_supports_weights() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=0, weights=[2.0, 1.0])
    by_item = {result.item: result for result in fused}
    assert by_item["a"].score == pytest.approx(2 / 1 + 1 / 2)
    assert by_item["b"].score == pytest.approx(2 / 2 + 1 / 1)
    assert fused[0].item == "a"


def test_rrf_ignores_duplicates_within_same_list() -> None:
    fused = reciprocal_rank_fusion([["a", "a", "b"]], k=60)
    by_item = {result.item: result for result in fused}
    assert by_item["a"].ranks == (1,)
    assert by_item["b"].ranks == (2,)
    assert by_item["a"].score == pytest.approx(1 / 61)
    assert by_item["b"].score == pytest.approx(1 / 62)


def test_rrf_supports_key_function() -> None:
    first = [{"id": "a", "text": "first a"}, {"id": "b", "text": "first b"}]
    second = [{"id": "b", "text": "second b"}, {"id": "c", "text": "second c"}]
    fused = reciprocal_rank_fusion([first, second], k=60, key=lambda item: item["id"])
    assert [result.item["id"] for result in fused] == ["b", "a", "c"]
    by_id = {result.item["id"]: result for result in fused}
    assert by_id["b"].item["text"] == "first b"
    assert by_id["b"].ranks == (2, 1)


def test_rrf_ties_keep_first_seen_order() -> None:
    fused = reciprocal_rank_fusion([["a"], ["b"]], k=60)
    assert isinstance(fused[0], FusedResult)
    assert [result.item for result in fused] == ["a", "b"]
    assert fused[0].score == fused[1].score


def test_rrf_empty_input() -> None:
    assert reciprocal_rank_fusion([], k=60) == []
    assert reciprocal_rank_fusion([[], []], k=60) == []


def test_rrf_validates_arguments() -> None:
    with pytest.raises(ValueError, match="k"):
        reciprocal_rank_fusion([["a"]], k=-1)
    with pytest.raises(ValueError, match="weights"):
        reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])
    with pytest.raises(ValueError, match="non-negative"):
        reciprocal_rank_fusion([["a"]], weights=[-1.0])
