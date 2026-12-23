"""Module 7: context assembly with citations and token budgeting."""

from hybrid_rag.context.config import ContextSettings, load_context_settings
from hybrid_rag.context.formatting import (
    format_citation_header,
    heading_text,
    make_snippet,
    render_passage,
    source_filename,
)
from hybrid_rag.context.models import AssembledContext, CitationEntry, ContextPassage
from hybrid_rag.context.parent import ParentLoader, QdrantParentLoader
from hybrid_rag.context.service import ContextAssemblyService

__all__ = [
    "AssembledContext",
    "CitationEntry",
    "ContextAssemblyService",
    "ContextPassage",
    "ContextSettings",
    "ParentLoader",
    "QdrantParentLoader",
    "format_citation_header",
    "heading_text",
    "load_context_settings",
    "make_snippet",
    "render_passage",
    "source_filename",
]
