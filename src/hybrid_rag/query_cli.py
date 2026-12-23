"""CLI for Module 4: process a user question into retrieval inputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from hybrid_rag.query.config import load_query_settings
from hybrid_rag.query.service import QueryProcessor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag-query",
        description="Normalize, rewrite, expand and filter a search query.",
    )
    parser.add_argument(
        "query",
        nargs="+",
        help="User question to process.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="YAML config (default: ./config.yaml when present).",
    )
    parser.add_argument(
        "--history-file",
        type=Path,
        help="JSON file containing a list of {role, content} messages.",
    )
    parser.add_argument(
        "--history",
        action="append",
        default=[],
        metavar="ROLE:TEXT",
        help="History message such as user:...; repeat in chronological order.",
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
        "--json",
        action="store_true",
        help="Print the full processed query as JSON.",
    )
    return parser


def _load_history(args: argparse.Namespace) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    if args.history_file is not None:
        if not args.history_file.exists():
            raise FileNotFoundError(f"History file not found: {args.history_file}")
        data: Any = json.loads(args.history_file.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("History file must contain a JSON list of messages.")
        for item in data:
            if not isinstance(item, dict):
                raise ValueError("Each history entry must be a JSON object.")
            history.append(item)

    for entry in args.history:
        role, separator, content = entry.partition(":")
        if not separator or not role.strip() or not content.strip():
            raise ValueError(f"Invalid --history entry {entry!r}; expected ROLE:TEXT.")
        history.append({"role": role.strip(), "content": content.strip()})
    return history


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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_query_settings(args.config)
        history = _load_history(args)
        ui_filters = _build_ui_filters(args)
        with QueryProcessor(settings=settings) as processor:
            processed = processor.process(
                " ".join(args.query),
                history=history,
                filters=ui_filters,
            )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(processed.model_dump(mode="json"), indent=2))
        return 0

    print(f"standalone_query: {processed.standalone_query}")
    print(f"language: {processed.language}")
    print(f"query_type: {processed.query_type.value}")
    print(f"weights: dense={processed.dense_weight} sparse={processed.sparse_weight}")
    filters_payload = processed.filters.model_dump(mode="json", exclude_defaults=True)
    print(f"filters: {json.dumps(filters_payload, sort_keys=True)}")
    for variant in processed.variants:
        print(f"variant[{variant.kind.value}]: {variant.query}")
    for warning in processed.warnings:
        print(f"warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
