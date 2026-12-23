"""CLI entry point that serves the Module 9 FastAPI application."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hybrid_rag.api.app import create_app
from hybrid_rag.api.config import load_api_settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag-serve",
        description="Run the hybrid RAG FastAPI server with Uvicorn.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="YAML config (default: ./config.yaml when present).",
    )
    parser.add_argument("--host", help="Bind host (overrides api.host).")
    parser.add_argument("--port", type=int, help="Bind port (overrides api.port).")
    parser.add_argument("--log-level", help="Uvicorn log level.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_api_settings(args.config)
        if args.host:
            settings = settings.model_copy(update={"host": args.host})
        if args.port is not None:
            if not 1 <= args.port <= 65535:
                raise ValueError("port must be between 1 and 65535")
            settings = settings.model_copy(update={"port": args.port})
        if args.log_level:
            settings = settings.model_copy(update={"log_level": args.log_level})
        app = create_app(settings=settings, config_path=args.config)
        import uvicorn

        uvicorn.run(
            app,
            host=settings.host,
            port=settings.port,
            log_level=settings.log_level.lower(),
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
