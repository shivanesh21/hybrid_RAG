"""CLI for Module 3: embed a document and index it in Qdrant."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hybrid_rag.embedding.config import load_embedding_settings
from hybrid_rag.indexing.config import load_indexing_settings
from hybrid_rag.indexing.service import IndexingService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag-index",
        description="Ingest, chunk, embed and index a document in Qdrant.",
    )
    parser.add_argument("source", help="Local file path or http(s) URL.")
    parser.add_argument(
        "--config",
        type=Path,
        help="YAML config (default: ./config.yaml when present).",
    )
    parser.add_argument("--mime", dest="mime", help="Override declared MIME type.")
    parser.add_argument("--title", help="Override the derived document title.")
    parser.add_argument(
        "--tag",
        action="append",
        default=[],
        help="Payload tag; repeat for multiple tags.",
    )
    parser.add_argument(
        "--memory",
        action="store_true",
        help="Use in-memory job/document state instead of PostgreSQL.",
    )
    parser.add_argument(
        "--deduplicate",
        action="store_true",
        help="Skip re-parsing content already present in the ingestion registry.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full indexing outcome as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        settings = load_indexing_settings(args.config)
        embedding_settings = load_embedding_settings(args.config)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.memory:
        settings = settings.model_copy(update={"state_backend": "memory"})

    try:
        with IndexingService(
            settings=settings,
            embedding_settings=embedding_settings,
        ) as service:
            outcome = service.index_source(
                args.source,
                declared_mime_type=args.mime,
                doc_title=args.title,
                tags=args.tag,
                deduplicate=args.deduplicate,
            )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(outcome.model_dump(mode="json"), indent=2))
        return 0

    print(f"status: {outcome.status}")
    print(f"job_id: {outcome.job.job_id}")
    print(f"doc_id: {outcome.doc_id}")
    print(f"chunks: {outcome.chunk_count}")
    print(f"indexed: {outcome.indexed_count}")
    print(f"deleted_existing: {outcome.deleted_existing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
