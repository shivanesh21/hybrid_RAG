"""Small CLI for inspecting Module 1 ingestion output."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hybrid_rag.ingestion.config import IngestionSettings
from hybrid_rag.ingestion.service import IngestionService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag-ingest",
        description="Validate, parse and deduplicate a document.",
    )
    parser.add_argument("source", help="Local file path or http(s) URL.")
    parser.add_argument(
        "--registry",
        type=Path,
        help="SQLite registry path (default: data/ingestion.db).",
    )
    parser.add_argument("--mime", dest="mime", help="Override declared MIME type.")
    parser.add_argument("--filename", help="Original filename for URL documents.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full IngestionResult as JSON, including all blocks.",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Use an in-memory registry (does not persist hashes).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = IngestionSettings()
    if args.registry:
        settings = settings.model_copy(update={"registry_path": args.registry})

    registry = None
    if args.no_dedup:
        from hybrid_rag.ingestion.registry import InMemoryDocumentRegistry

        registry = InMemoryDocumentRegistry()

    with IngestionService(settings=settings, registry=registry) as service:
        try:
            if args.source.lower().startswith(("http://", "https://")):
                result = service.ingest_url(
                    args.source,
                    filename=args.filename,
                    declared_mime_type=args.mime,
                )
            else:
                result = service.ingest_path(args.source, declared_mime_type=args.mime)
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    if args.json:
        print(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return 0

    document = result.document
    print(f"status: {result.status}")
    print(f"doc_id: {document.doc_id}")
    print(f"source: {document.source}")
    print(f"mime: {document.mime_type}")
    print(f"pages: {document.page_count}")
    print(f"blocks: {len(result.blocks)}")
    for warning in result.warnings:
        print(f"warning: {warning}")
    for block in result.blocks:
        heading = " > ".join(block.heading_path)
        location = f"p.{block.page}"
        prefix = f"[{location}] {block.block_type}"
        if heading:
            prefix += f" ({heading})"
        preview = block.text.replace("\n", " ⏎ ")
        if len(preview) > 180:
            preview = preview[:177] + "..."
        print(f"{prefix}: {preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
