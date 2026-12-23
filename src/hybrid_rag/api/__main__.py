"""Allow ``python -m hybrid_rag.api`` to start the API server."""

from hybrid_rag.api_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
