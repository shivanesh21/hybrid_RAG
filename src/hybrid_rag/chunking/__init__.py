"""Module 2: structure-aware chunking for retrieval."""

from hybrid_rag.chunking.config import ChunkingSettings, load_chunking_settings
from hybrid_rag.chunking.models import Chunk
from hybrid_rag.chunking.service import ChunkingService, derive_doc_title

__all__ = [
    "Chunk",
    "ChunkingService",
    "ChunkingSettings",
    "derive_doc_title",
    "load_chunking_settings",
]
