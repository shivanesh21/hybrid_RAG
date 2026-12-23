"""CLI for Module 5: process a question and retrieve fused candidates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from hybrid_rag.embedding.config import load_embedding_settings
from hybrid_rag.indexing.config import load_indexing_settings
from hybrid_rag.query.config import load_query_settings
from hybrid_rag.query.service import QueryProcessor
from hybrid_rag.retrieval.config import load_retrieval_settings
from hybrid_rag.retrieval.service import RetrievalService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag-retrieve",
        description="Retrieve and fuse dense + sparse Qdrant candidates for a question.",
    )
    parser.add_argument("query", nargs="+", help="User question to retrieve for.")
    parser.add_argument(
        "--config",
        type=Path,
        help="YAML config (default: ./config.yaml when present).",
    )
    parser.add_argument(
        "--doc-id",
        action="append",
        default=[],
        help="Filter by document id; repeat for multiple ids.",
    )
    parser.add_argument(
        "--document",
        action="append",
        default=[],
        help="Filter by document title; repeat for multiple titles.",
    )
    parser.add_argument(
        "--tag",
        action="append",
        default=[],
        help="Filter by tag; repeat for multiple tags.",
    )
    parser.add_argument(
        "--source-type",
        action="append",
        default=[],
        help="Filter by source type (pdf, docx, markdown, ...); repeatable.",
    )
    parser.add_argument("--date-from", help="Inclusive ISO date/datetime lower bound.")
    parser.add_argument("--date-to", help="Inclusive ISO date/datetime upper bound.")
    parser.add_argument(
        "--fusion-method",
        choices=["rrf", "weighted_rrf", "dense_only", "bm25_only"],
        help="Override retrieval.fusion_method for this run.",
    )
    parser.add_argument("--dense-top-k", type=int, help="Override retrieval.dense_top_k.")
    parser.add_argument("--sparse-top-k", type=int, help="Override retrieval.sparse_top_k.")
    parser.add_argument("--fusion-top-n", type=int, help="Override retrieval.fusion_top_n.")
    parser.add_argument("--rrf-k", type=int, help="Override retrieval.rrf_k.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full retrieval result as JSON.",
    )
    return parser


def _build_ui_filters(args: argparse.Namespace) -> dict[str, Any] | None:
    filters: dict[str, Any] = {}
    if args.doc_id:
        filters["doc_ids"] = args.doc_id
    if args.document:
        filters["doc_titles"] = args.document
    if args.tag:
        filters["tags"] = args.tag
    if args.source_type:
        filters["source_types"] = args.source_type
    if args.date_from:
        filters["date_from"] = args.date_from
    if args.date_to:
        filters["date_to"] = args.date_to
    return filters or None


def _apply_overrides(settings: Any, args: argparse.Namespace) -> Any:
    updates: dict[str, Any] = {}
    if args.fusion_method is not None:
        updates["fusion_method"] = args.fusion_method
    if args.dense_top_k is not None:
        updates["dense_top_k"] = args.dense_top_k
    if args.sparse_top_k is not None:
        updates["sparse_top_k"] = args.sparse_top_k
    if args.fusion_top_n is not None:
        updates["fusion_top_n"] = args.fusion_top_n
    if args.rrf_k is not None:
        updates["rrf_k"] = args.rrf_k
    if not updates:
        return settings
    model_type = type(settings)
    return model_type(**{**settings.model_dump(), **updates})


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        query_settings = load_query_settings(args.config)
        retrieval_settings = load_retrieval_settings(args.config)
        retrieval_settings = _apply_overrides(retrieval_settings, args)
        indexing_settings = load_indexing_settings(args.config)
        embedding_settings = load_embedding_settings(args.config)
        ui_filters = _build_ui_filters(args)
        with QueryProcessor(settings=query_settings) as processor:
            processed = processor.process(" ".join(args.query), filters=ui_filters)
        with RetrievalService(
            settings=retrieval_settings,
            indexing_settings=indexing_settings,
            embedding_settings=embedding_settings,
        ) as retriever:
            result = retriever.retrieve(processed)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.model_dump(mode="json"), indent=2))
        return 0

    print(f"query: {result.query}")
    print(f"fusion_method: {result.fusion_method}")
    print(f"candidates: {len(result.candidates)}")
    print(f"dense_count: {result.dense_count}")
    print(f"sparse_count: {result.sparse_count}")
    for rank, candidate in enumerate(result.candidates, start=1):
        print(
            f"{rank}. score={candidate.fused_score:.6f} "
            f"label={candidate.match_label} "
            f"dense_rank={candidate.dense_rank} "
            f"sparse_rank={candidate.sparse_rank} "
            f"doc_id={candidate.doc_id}"
        )
        print(f"   {candidate.text[:160]}")
    for warning in result.warnings:
        print(f"warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
