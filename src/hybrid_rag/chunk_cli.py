"""CLI for inspecting Module 2 chunk output."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hybrid_rag.chunking import ChunkingService, ChunkingSettings, load_chunking_settings
from hybrid_rag.ingestion.config import IngestionSettings
from hybrid_rag.ingestion.registry import InMemoryDocumentRegistry
from hybrid_rag.ingestion.service import IngestionService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag-chunk",
        description="Ingest a document and split it into retrieval chunks.",
    )
    parser.add_argument("source", help="Local file path or http(s) URL.")
    parser.add_argument(
        "--config",
        type=Path,
        help="Chunking YAML config (default: ./config.yaml when present).",
    )
    parser.add_argument("--registry", type=Path, help="SQLite registry path.")
    parser.add_argument("--mime", dest="mime", help="Override declared MIME type.")
    parser.add_argument("--title", help="Override the derived document title.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print all chunks as JSON.",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Use an in-memory registry instead of the persistent one.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = IngestionSettings()
    if args.registry:
        settings = settings.model_copy(update={"registry_path": args.registry})

    try:
        chunking_settings = (
            ChunkingSettings.from_yaml(args.config) if args.config else load_chunking_settings()
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    registry = InMemoryDocumentRegistry() if args.no_dedup else None
    with IngestionService(settings=settings, registry=registry) as service:
        try:
            if args.source.lower().startswith(("http://", "https://")):
                result = service.ingest_url(args.source, declared_mime_type=args.mime)
            else:
                result = service.ingest_path(args.source, declared_mime_type=args.mime)
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    chunks = ChunkingService(settings=chunking_settings).chunk_result(
        result,
        doc_title=args.title,
    )

    if args.json:
        print(json.dumps([chunk.model_dump(mode="json") for chunk in chunks], indent=2))
        return 0

    print(f"status: {result.status}")
    print(f"doc_id: {result.document.doc_id}")
    print(f"chunks: {len(chunks)}")
    for chunk in chunks:
        heading = " > ".join(chunk.heading_path)
        location = (
            f"p.{chunk.page_start}"
            if chunk.page_start == chunk.page_end
            else f"p.{chunk.page_start}-{chunk.page_end}"
        )
        prefix = f"[{location}] #{chunk.chunk_index} {chunk.token_count}t"
        if heading:
            prefix += f" ({heading})"
        preview = chunk.text.replace("\n", " \u23ce ")
        if len(preview) > 180:
            preview = preview[:177] + "..."
        print(f"{prefix}: {preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
