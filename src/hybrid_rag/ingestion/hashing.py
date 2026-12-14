"""Content hashing used for document identity and deduplication."""

from __future__ import annotations

import hashlib
from pathlib import Path

_CHUNK_SIZE = 1024 * 1024


def sha256_file(path: str | Path, chunk_size: int = _CHUNK_SIZE) -> str:
    """Compute a streaming SHA-256 hash without loading the file into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def doc_id_from_hash(sha256: str) -> str:
    """Create a readable, stable document id from a content hash."""

    return f"doc_{sha256[:24]}"
