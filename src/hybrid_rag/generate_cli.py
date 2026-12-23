"""CLI for Module 8: grounded generation with citations and SSE output."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hybrid_rag.context.config import load_context_settings
from hybrid_rag.context.service import ContextAssemblyService
from hybrid_rag.embedding.config import load_embedding_settings
from hybrid_rag.generation.config import load_generation_settings
from hybrid_rag.generation.models import ChatMessage, DoneEvent, TokenEvent
from hybrid_rag.generation.service import GenerationService
from hybrid_rag.indexing.config import load_indexing_settings
from hybrid_rag.query.config import load_query_settings
from hybrid_rag.query.service import QueryProcessor
from hybrid_rag.reranking.config import load_rerank_settings
from hybrid_rag.reranking.service import RerankingService
from hybrid_rag.retrieval.config import load_retrieval_settings
from hybrid_rag.retrieval.service import RetrievalService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag-generate",
        description="Retrieve, rerank, assemble context and generate a grounded answer.",
    )
    parser.add_argument("query", nargs="+", help="User question to answer.")
    parser.add_argument(
        "--config",
        type=Path,
        help="YAML config (default: ./config.yaml when present).",
    )
    parser.add_argument(
        "--history-file",
        type=Path,
        help="JSON list of prior {'role': 'user'|'assistant', 'content': ...} turns.",
    )
    parser.add_argument(
        "--token-budget",
        type=int,
        help="Override context.token_budget for this run.",
    )
    parser.add_argument(
        "--order-mode",
        choices=("relevance", "document_page"),
        help="Context ordering: relevance or document_page.",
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
        "--sse",
        action="store_true",
        help="Print raw Server-Sent Events (token/done/error frames).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the final GenerationResult as JSON (non-streaming display).",
    )
    return parser


def _load_history(path: Path | None) -> list[ChatMessage]:
    if path is None:
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("history file must contain a JSON list of messages")
    return [ChatMessage.model_validate(item) for item in raw]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        query_settings = load_query_settings(args.config)
        retrieval_settings = load_retrieval_settings(args.config)
        indexing_settings = load_indexing_settings(args.config)
        embedding_settings = load_embedding_settings(args.config)
        rerank_settings = load_rerank_settings(args.config)
        context_settings = load_context_settings(args.config)
        generation_settings = load_generation_settings(args.config)
        history = _load_history(args.history_file)
        question = " ".join(args.query)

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
            processed = processor.process(question)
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
            assembled = assembler.assemble_reranked(reranked)
        with GenerationService(settings=generation_settings) as generator:
            if args.json:
                result = generator.generate(question, assembled, history=history)
            elif args.sse:
                had_error = False
                for frame in generator.stream_sse(
                    question,
                    assembled,
                    history=history,
                ):
                    if frame.startswith("event: error"):
                        had_error = True
                    sys.stdout.write(frame)
                    sys.stdout.flush()
                return 1 if had_error else 0
            else:
                final_result = None
                for event in generator.stream(
                    question,
                    assembled,
                    history=history,
                ):
                    if isinstance(event, TokenEvent):
                        sys.stdout.write(event.text)
                        sys.stdout.flush()
                    elif isinstance(event, DoneEvent):
                        final_result = event.result
                if final_result is None:
                    raise RuntimeError("generation stream ended without a result")
                result = final_result
                sys.stdout.write("\n\n")
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.model_dump(mode="json"), indent=2))
        return 0

    sources = result.citations or result.closest_sources
    if result.abstained:
        print("low_confidence: True")
    if sources:
        print("Sources:" if not result.abstained else "Closest sources:")
        for card in sources:
            page = f"p.{card.page}" if card.page is not None else "p.?"
            location = f"{card.source_filename}, {page}"
            if card.heading:
                location = f"{location}, {card.heading}"
            print(f"{card.tag} {location} (doc_id={card.doc_id}, chunk_id={card.chunk_id})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
