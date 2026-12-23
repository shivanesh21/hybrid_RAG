"""CLI for Module 7: retrieve, rerank and assemble a cited context window."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hybrid_rag.context.config import load_context_settings
from hybrid_rag.context.service import ContextAssemblyService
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
        prog="hybrid-rag-context",
        description="Retrieve, re-rank and assemble a citation-tagged context window.",
    )
    parser.add_argument("query", nargs="+", help="User question to build context for.")
    parser.add_argument(
        "--config",
        type=Path,
        help="YAML config (default: ./config.yaml when present).",
    )
    parser.add_argument(
        "--token-budget",
        type=int,
        help="Override context.token_budget for this run.",
    )
    parser.add_argument(
        "--order-mode",
        choices=("relevance", "document_page"),
        help="Keep relevance order or regroup by document and page.",
    )
    parser.add_argument(
        "--no-parent-child",
        action="store_true",
        help="Keep child chunks instead of replacing them with parent sections.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        help="Override reranking.top_k for this run.",
    )
    parser.add_argument(
        "--disable-reranker",
        action="store_true",
        help="Keep fused retrieval order without running the cross-encoder.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full assembled context as JSON.",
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
        context_settings = load_context_settings(args.config)

        if args.top_k is not None:
            rerank_settings = rerank_settings.model_copy(
                update={
                    "top_k": args.top_k,
                    "candidate_limit": max(rerank_settings.candidate_limit, args.top_k),
                }
            )
        if args.disable_reranker:
            rerank_settings = rerank_settings.model_copy(update={"enabled": False})

        context_updates: dict[str, object] = {}
        if args.token_budget is not None:
            context_updates["token_budget"] = args.token_budget
        if args.order_mode is not None:
            context_updates["order_mode"] = args.order_mode
        if args.no_parent_child:
            context_updates["use_parent_child"] = False
        if context_updates:
            context_settings = context_settings.model_copy(update=context_updates)

        with QueryProcessor(settings=query_settings) as processor:
            processed = processor.process(" ".join(args.query))
        with RetrievalService(
            settings=retrieval_settings,
            indexing_settings=indexing_settings,
            embedding_settings=embedding_settings,
        ) as retriever:
            retrieval = retriever.retrieve(processed)
        with RerankingService(settings=rerank_settings) as reranker:
            reranked = reranker.rerank_result(retrieval)
        with ContextAssemblyService(
            settings=context_settings,
            indexing_settings=indexing_settings,
        ) as assembler:
            result = assembler.assemble_reranked(reranked)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.model_dump(mode="json"), indent=2))
        return 0

    print(f"query: {result.query}")
    print(f"order_mode: {result.order_mode}")
    print(f"used_tokens: {result.used_tokens}/{result.token_budget}")
    print(f"passages: {len(result.passages)}")
    print(f"low_confidence: {result.low_confidence}")
    if result.context_text:
        print()
        print(result.context_text)
    for tag, entry in result.citation_map.items():
        print(
            f"citation {tag}: chunk_id={entry.chunk_id} doc_id={entry.doc_id} "
            f"page={entry.page} source={entry.source_filename}"
        )
    for warning in result.warnings:
        print(f"warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
