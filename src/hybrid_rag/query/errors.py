"""Errors raised by Module 4 query processing."""

from __future__ import annotations


class QueryProcessingError(Exception):
    """A query could not be normalized, rewritten or expanded."""
