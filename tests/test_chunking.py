from __future__ import annotations

from hybrid_rag.chunking import ChunkingService, ChunkingSettings, derive_doc_title
from hybrid_rag.chunking.tokenization import count_tokens
from hybrid_rag.ingestion.models import RawBlock


def make_block(
    text: str,
    *,
    block_type: str = "paragraph",
    page: int = 1,
    heading_path: list[str] | None = None,
    doc_id: str = "doc_test",
) -> RawBlock:
    return RawBlock(
        doc_id=doc_id,
        page=page,
        block_type=block_type,  # type: ignore[arg-type]
        heading_path=heading_path or [],
        text=text,
    )


def make_service(**overrides: int | bool) -> ChunkingService:
    values: dict[str, int | bool] = {
        "chunk_size": 80,
        "overlap": 10,
        "min_chunk_tokens": 1,
    }
    values.update(overrides)
    return ChunkingService(settings=ChunkingSettings.model_validate(values))


def chunk_blocks(blocks: list[RawBlock], **overrides: int | bool):
    return make_service(**overrides).chunk_blocks(
        blocks,
        doc_id="doc_test",
        doc_title="Test Document",
    )


def test_groups_blocks_under_nearest_heading() -> None:
    blocks = [
        make_block("Chapter One", block_type="heading", heading_path=["Chapter One"]),
        make_block("Alpha text.", heading_path=["Chapter One"]),
        make_block("Chapter Two", block_type="heading", heading_path=["Chapter Two"]),
        make_block("Beta text.", page=2, heading_path=["Chapter Two"]),
    ]
    chunks = chunk_blocks(blocks)
    assert [chunk.heading_path for chunk in chunks] == [["Chapter One"], ["Chapter Two"]]
    assert chunks[0].embed_text == "Chapter One: Alpha text."
    assert chunks[1].embed_text == "Chapter Two: Beta text."
    assert chunks[1].page_start == 2


def test_heading_only_sections_emit_no_chunks() -> None:
    blocks = [
        make_block("Empty", block_type="heading", heading_path=["Empty"]),
        make_block("Real", block_type="heading", heading_path=["Real"]),
        make_block("Body.", heading_path=["Real"]),
        make_block("Trailing", block_type="heading", heading_path=["Trailing"]),
    ]
    chunks = chunk_blocks(blocks)
    assert len(chunks) == 1
    assert chunks[0].heading_path == ["Real"]


def test_sentence_boundaries_and_overlap() -> None:
    sentences = [
        "Alpha sentence number one.",
        "Beta sentence number two.",
        "Gamma sentence number three.",
        "Delta sentence number four.",
        "Epsilon sentence number five.",
        "Zeta sentence number six.",
    ]
    chunks = chunk_blocks(
        [make_block(" ".join(sentences), heading_path=["Section"])],
        chunk_size=20,
        overlap=10,
    )
    assert len(chunks) == 5
    for chunk in chunks:
        assert chunk.token_count <= 20
        assert chunk.token_count == count_tokens(chunk.text)
        assert chunk.text.endswith(".")
    # The last sentence of one chunk is repeated at the start of the next.
    assert chunks[1].text.startswith("Beta sentence number two.")
    assert "Beta sentence number two." in chunks[0].text
    assert chunks[2].text.startswith("Gamma sentence number three.")


def test_small_chunks_are_merged_into_neighbour() -> None:
    blocks = [
        make_block("alpha " * 12, heading_path=["Section"]),
        make_block("Tiny end.", heading_path=["Section"]),
    ]
    chunks = chunk_blocks(blocks, chunk_size=26, overlap=0, min_chunk_tokens=10)
    assert len(chunks) == 1
    assert "Tiny end." in chunks[0].text


def test_page_span_covers_contributing_blocks() -> None:
    blocks = [
        make_block("First part.", page=2, heading_path=["Section"]),
        make_block("Second part.", page=3, heading_path=["Section"]),
    ]
    chunks = chunk_blocks(blocks, chunk_size=100)
    assert len(chunks) == 1
    assert chunks[0].page_start == 2
    assert chunks[0].page_end == 3


def test_small_table_is_never_split() -> None:
    table = "| Name | Value |\n" "| --- | --- |\n" "| alpha | 42 |\n" "| beta | 7 |"
    chunks = chunk_blocks([make_block(table, block_type="table")], chunk_size=100)
    assert len(chunks) == 1
    assert chunks[0].text == table
    assert "table_parts" not in chunks[0].metadata


def test_oversized_table_splits_by_rows_and_repeats_header() -> None:
    header = "| Metric | Description |"
    separator = "| --- | --- |"
    rows = [
        f"| metric_{index} | This row carries enough words to consume budget {index} |"
        for index in range(8)
    ]
    table = "\n".join([header, separator, *rows])
    chunks = chunk_blocks([make_block(table, block_type="table")], chunk_size=30)
    assert len(chunks) >= 2

    collected: list[str] = []
    for chunk in chunks:
        lines = chunk.text.splitlines()
        assert lines[0] == header
        assert lines[1] == separator
        collected.extend(lines[2:])
        assert chunk.metadata["table_parts"] == len(chunks)
    assert collected == rows
    assert [chunk.metadata["table_part"] for chunk in chunks] == list(range(1, len(chunks) + 1))


def test_small_code_block_is_never_split() -> None:
    code = "def add(a, b):\n    return a + b"
    chunks = chunk_blocks([make_block(code, block_type="code")], chunk_size=100)
    assert len(chunks) == 1
    assert chunks[0].text == code
    assert "code_parts" not in chunks[0].metadata


def test_oversized_code_splits_by_complete_lines() -> None:
    lines = [f"result_{index} = compute({index})" for index in range(20)]
    code = "\n".join(lines)
    chunks = chunk_blocks([make_block(code, block_type="code")], chunk_size=20)
    assert len(chunks) > 1
    rebuilt: list[str] = []
    for chunk in chunks:
        rebuilt.extend(chunk.text.splitlines())
        assert chunk.metadata["code_parts"] == len(chunks)
    assert rebuilt == lines


def test_lists_keep_items_on_separate_lines() -> None:
    blocks = [
        make_block("Intro.", heading_path=["Section"]),
        make_block("- one\n- two\n  - nested", block_type="list", heading_path=["Section"]),
    ]
    chunks = chunk_blocks(blocks, chunk_size=100)
    assert len(chunks) == 1
    assert "- one\n- two\n  - nested" in chunks[0].text


def test_chunk_ids_and_indices_are_deterministic() -> None:
    blocks = [make_block("Stable content. " * 10, heading_path=["Section"])]
    first = chunk_blocks(blocks, chunk_size=20)
    second = chunk_blocks(blocks, chunk_size=20)
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert [chunk.chunk_index for chunk in first] == list(range(len(first)))
    assert [chunk.model_dump() for chunk in first] == [chunk.model_dump() for chunk in second]


def test_empty_blocks_returns_no_chunks() -> None:
    assert chunk_blocks([]) == []


def test_derive_doc_title() -> None:
    blocks = [
        make_block("Top", block_type="heading", heading_path=["Top"]),
        make_block("Body.", heading_path=["Top"]),
    ]
    assert derive_doc_title(blocks, "/tmp/manual.pdf") == "Top"
    assert derive_doc_title([make_block("Body.")], "/tmp/manual.pdf") == "manual"
    assert derive_doc_title([make_block("Body.")], "C:\\docs\\guide.md") == "guide"
    assert derive_doc_title([make_block("Body.")], "") == "Untitled"


def test_parent_child_chunks_link_and_contain() -> None:
    sentences = [f"Parent child sentence number {index} is here." for index in range(1, 16)]
    chunks = chunk_blocks(
        [make_block(" ".join(sentences), heading_path=["Chapter"])],
        use_parent_child=True,
        parent_chunk_size=60,
        parent_overlap=0,
        child_chunk_size=20,
        child_overlap=4,
        min_chunk_tokens=1,
    )
    parents = [chunk for chunk in chunks if chunk.metadata["chunk_role"] == "parent"]
    children = [chunk for chunk in chunks if chunk.metadata["chunk_role"] == "child"]
    assert len(parents) >= 2
    assert len(children) >= 2
    parent_by_id = {parent.chunk_id: parent for parent in parents}
    for child in children:
        assert child.parent_id in parent_by_id
        assert child.text in parent_by_id[child.parent_id or ""].text
    for parent in parents:
        assert parent.parent_id is None
        assert parent.token_count <= 60
    for child in children:
        assert child.token_count <= 20
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.embed_text.startswith("Chapter: ") for chunk in chunks)
