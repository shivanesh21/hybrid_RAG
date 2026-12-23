"""Reciprocal rank fusion for multi-query result lists."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class FusedResult:
    """One fused item with its score and rank in each input list."""

    item: Any
    score: float
    ranks: tuple[int | None, ...]


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[Any]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
    key: Callable[[Any], Any] | None = None,
) -> list[FusedResult]:
    """Merge ranked result lists with reciprocal rank fusion.

    Score for item ``d`` is ``sum(weight_i / (k + rank_i(d)))`` over the lists
    containing it, where rank is 1-based.  Duplicate items within one list
    are ignored, ties keep first-seen order, and a higher score sorts first.
    """

    if k < 0:
        raise ValueError("k must be non-negative")
    if weights is not None:
        if len(weights) != len(result_lists):
            raise ValueError("weights must have one value per result list")
        if any(weight < 0 for weight in weights):
            raise ValueError("weights must be non-negative")

    scores: dict[Any, float] = {}
    rank_lists: dict[Any, list[int | None]] = {}
    originals: dict[Any, Any] = {}
    first_seen: dict[Any, int] = {}
    order = 0

    for list_index, results in enumerate(result_lists):
        weight = weights[list_index] if weights is not None else 1.0
        seen_in_list: set[Any] = set()
        rank = 0
        for item in results:
            item_key = key(item) if key is not None else item
            if item_key in seen_in_list:
                continue
            seen_in_list.add(item_key)
            rank += 1
            if item_key not in rank_lists:
                rank_lists[item_key] = [None] * len(result_lists)
                originals[item_key] = item
                first_seen[item_key] = order
                order += 1
            rank_lists[item_key][list_index] = rank
            scores[item_key] = scores.get(item_key, 0.0) + weight / (k + rank)

    ordered = sorted(
        scores,
        key=lambda item_key: (-scores[item_key], first_seen[item_key]),
    )
    return [
        FusedResult(
            item=originals[item_key],
            score=scores[item_key],
            ranks=tuple(rank_lists[item_key]),
        )
        for item_key in ordered
    ]
