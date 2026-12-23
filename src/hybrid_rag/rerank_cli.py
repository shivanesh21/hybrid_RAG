"""CLI for Module 6: retrieve fused candidates and re-rank the top 30."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hybrid_rag.embedding.config import load_embedding_settings
from hybrid_rag.indexing.config import load_indexing_settings
from hybrid_rag.query.config import load_query_settings
from hybrid_rag.query.service import QueryProcessor
from hybrid_rag.reranking.config import load_rerank_settings
from hybrid_rag.reranking.service import RerankingService
from hybrid_rag.retrieval.config import load_retrieval_settings
from hybrid_rag.retrieval.service import RetrievalService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag-rerank",
        description="Retrieve fused candidates and re-rank them with a cross-encoder.",
    )
    parser.add_argument("query", nargs="+", help="User question to retrieve/re-rank for.")
    parser.add_argument(
        "--config",
        type=Path,
        help="YAML config (default: ./config.yaml when present).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        help="Override reranking.top_k for this run.",
    )
    parser.add_argument(
        "--disable-reranker",
        action="store_true",
        help="Return fused order without running the cross-encoder.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full rerank result as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        query_settings = load_query_settings(args.config)
        retrieval_settings = load_retrieval_settings(args.config)
        indexing_settings = load_indexing_settings(args.config)
        embedding_settings = load_embedding_settings(args.config)
        rerank_settings = load_rerank_settings(args.config)
        if args.top_k is not None:
            rerank_settings = rerank_settings.model_copy(
                update={
                    "top_k": args.top_k,
                    "candidate_limit": max(rerank_settings.candidate_limit, args.top_k),
                }
            )
        if args.disable_reranker:
            rerank_settings = rerank_settings.model_copy(update={"enabled": False})
        with QueryProcessor(settings=query_settings) as processor:
            processed = processor.process(" ".join(args.query))
        with RetrievalService(
            settings=retrieval_settings,
            indexing_settings=indexing_settings,
            embedding_settings=embedding_settings,
        ) as retriever:
            retrieval = retriever.retrieve(processed)
        with RerankingService(settings=rerank_settings) as reranker:
            result = reranker.rerank_result(retrieval)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.model_dump(mode="json"), indent=2))
        return 0

    print(f"query: {result.query}")
    print(f"reranker: {result.reranker}")
    print(f"results: {len(result.results)}")
    print(f"low_confidence: {result.low_confidence}")
    print(f"best_score: {result.best_score}")
    for hit in result.results:
        candidate = hit.candidate
        print(
            f"{hit.rank}. rerank_score={hit.rerank_score:.6f} "
            f"fused_score={candidate.fused_score:.6f} "
            f"label={candidate.match_label} doc_id={candidate.doc_id}"
        )
        print(f"   {candidate.text[:160]}")
    for warning in result.warnings:
        print(f"warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
