"""Query/document text preparation for embedding."""

from __future__ import annotations


def format_query(query: str, prefix: str) -> str:
    """Prepend the retrieval query prefix to a query, never to documents."""

    if prefix and not query.startswith(prefix):
        return f"{prefix}{query}"
    return query
