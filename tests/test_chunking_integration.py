from __future__ import annotations

from pathlib import Path

from hybrid_rag.chunking import ChunkingService, ChunkingSettings
from hybrid_rag.ingestion import IngestionService, InMemoryDocumentRegistry

MARKDOWN = """# Guide

Intro paragraph sentence one. Intro paragraph sentence two.

## Setup

1. Install the package
2. Run the pipeline

```python
print('hello')
```

| Name | Value |
| --- | --- |
| alpha | 42 |
| beta | 7 |

## Details

Closing paragraph sentence one. Closing paragraph sentence two.
"""


def test_chunks_from_ingested_markdown(tmp_path: Path) -> None:
    path = tmp_path / "guide.md"
    path.write_text(MARKDOWN, encoding="utf-8")

    with IngestionService(registry=InMemoryDocumentRegistry()) as service:
        result = service.ingest_path(path)

    chunker = ChunkingService(
        settings=ChunkingSettings(
            chunk_size=60,
            overlap=10,
            min_chunk_tokens=1,
        )
    )
    chunks = chunker.chunk_result(result)

    assert chunks
    assert all(chunk.doc_id == result.document.doc_id for chunk in chunks)
    assert all(chunk.doc_title == "Guide" for chunk in chunks)
    allowed_paths = [["Guide"], ["Guide", "Setup"], ["Guide", "Details"]]
    assert all(chunk.heading_path in allowed_paths for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        breadcrumb = " > ".join(chunk.heading_path)
        assert chunk.embed_text.startswith(f"{breadcrumb}: ")

    table_chunk = next(chunk for chunk in chunks if "| Name | Value |" in chunk.text)
    assert table_chunk.heading_path == ["Guide", "Setup"]
    code_chunk = next(chunk for chunk in chunks if "print('hello')" in chunk.text)
    assert code_chunk.heading_path == ["Guide", "Setup"]


def test_duplicate_ingestion_yields_no_chunks(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.md"
    path.write_text("# Title\n\nBody text.", encoding="utf-8")
    registry = InMemoryDocumentRegistry()
    with IngestionService(registry=registry) as service:
        first = service.ingest_path(path)
        second = service.ingest_path(path)

    chunker = ChunkingService(settings=ChunkingSettings())
    assert chunker.chunk_result(first)
    assert second.status == "duplicate"
    assert chunker.chunk_result(second) == []


def test_title_override_is_applied(tmp_path: Path) -> None:
    path = tmp_path / "untitled.md"
    path.write_text("# Derived Title\n\nBody.", encoding="utf-8")
    with IngestionService(registry=InMemoryDocumentRegistry()) as service:
        result = service.ingest_path(path)
    chunks = ChunkingService(settings=ChunkingSettings()).chunk_result(
        result,
        doc_title="Custom Title",
    )
    assert chunks[0].doc_title == "Custom Title"
