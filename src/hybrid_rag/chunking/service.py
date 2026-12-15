"""Structure-aware chunking engine.

Blocks are grouped into sections by heading, split at sentence boundaries
when possible, and packed into token-budgeted chunks.  Tables and code blocks
are never cut across a chunk boundary; oversized ones are split by rows or
lines.  The heading breadcrumb is prepended to :attr:`Chunk.embed_text`.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

from hybrid_rag.chunking.config import ChunkingSettings, load_chunking_settings
from hybrid_rag.chunking.models import Chunk
from hybrid_rag.chunking.splitters import split_code, split_markdown_table
from hybrid_rag.chunking.tokenization import (
    count_tokens,
    split_sentences,
    split_text_by_tokens,
)
from hybrid_rag.ingestion.models import BlockType, IngestionResult, RawBlock

_UnitKind = Literal["sentence", "list_item", "word", "table", "code"]
_ChunkRole = Literal["chunk", "parent", "child"]
_ATOMIC_KINDS = frozenset({"table", "code"})


@dataclass(slots=True)
class _Unit:
    order: int
    text: str
    tokens: int
    page: int
    block_type: BlockType
    block_id: int
    kind: _UnitKind
    part_index: int | None = None
    part_count: int | None = None


@dataclass(slots=True)
class _Plan:
    units: list[_Unit]
    heading_path: list[str]
    section_index: int


@dataclass(slots=True)
class _Section:
    heading_path: list[str]
    blocks: list[RawBlock]
    index: int


class ChunkingService:
    """Turn ingested blocks into retrieval chunks.

    ``ChunkingService()`` reads ``config.yaml`` when present and otherwise
    uses :class:`ChunkingSettings` defaults.  Pass explicit ``settings`` to
    bypass the file, or ``config_path`` to read a different file.
    """

    def __init__(
        self,
        settings: ChunkingSettings | None = None,
        *,
        config_path: str | None = None,
    ) -> None:
        if settings is not None and config_path is not None:
            raise ValueError("Pass either settings or config_path, not both")
        self.settings = settings if settings is not None else load_chunking_settings(config_path)

    def chunk_result(
        self,
        result: IngestionResult,
        *,
        doc_title: str | None = None,
    ) -> list[Chunk]:
        """Chunk an :class:`IngestionResult`; duplicates yield no chunks."""

        if result.status != "indexed" or not result.blocks:
            return []
        document = result.document
        title = doc_title or derive_doc_title(result.blocks, document.source)
        return self.chunk_blocks(
            result.blocks,
            doc_id=document.doc_id,
            doc_title=title,
            source=document.source,
            mime_type=document.mime_type,
        )

    def chunk_blocks(
        self,
        blocks: Sequence[RawBlock],
        *,
        doc_id: str | None = None,
        doc_title: str | None = None,
        source: str = "",
        mime_type: str = "",
    ) -> list[Chunk]:
        """Chunk a sequence of raw blocks from one document."""

        block_list = list(blocks)
        if not block_list:
            return []
        resolved_doc_id = doc_id or block_list[0].doc_id
        title = doc_title or derive_doc_title(block_list, source)
        emitter = _Emitter(
            settings=self.settings,
            doc_id=resolved_doc_id,
            doc_title=title,
            source=source,
            mime_type=mime_type,
        )
        for section in _group_sections(block_list):
            self._emit_section(section, emitter)
        return emitter.chunks

    def _emit_section(self, section: _Section, emitter: _Emitter) -> None:
        settings = self.settings
        if settings.use_parent_child:
            parent_units = _build_units(section.blocks, settings.parent_chunk_size)
            parents = _pack_units(
                parent_units,
                section,
                settings.parent_chunk_size,
                settings.parent_overlap,
            )
            for parent in parents:
                parent_chunk = emitter.emit(parent, role="parent")
                child_units = _refine_units(parent.units, settings.child_chunk_size)
                children = _pack_units(
                    child_units,
                    section,
                    settings.child_chunk_size,
                    settings.child_overlap,
                )
                children = _merge_small(children, settings.min_chunk_tokens)
                for child in children:
                    emitter.emit(
                        child,
                        role="child",
                        parent_id=parent_chunk.chunk_id,
                        parent_index=parent_chunk.chunk_index,
                    )
            return

        units = _build_units(section.blocks, settings.chunk_size)
        plans = _pack_units(units, section, settings.chunk_size, settings.overlap)
        plans = _merge_small(plans, settings.min_chunk_tokens)
        for plan in plans:
            emitter.emit(plan, role="chunk")


def derive_doc_title(blocks: Sequence[RawBlock], source: str = "") -> str:
    """Use the first level-one heading, then any heading, then the filename."""

    for block in blocks:
        if block.block_type == "heading" and len(block.heading_path) <= 1:
            title = block.text.strip()
            if title:
                return title
    for block in blocks:
        if block.block_type == "heading":
            title = block.text.strip()
            if title:
                return title
    return _title_from_source(source)


def _title_from_source(source: str) -> str:
    if not source:
        return "Untitled"
    path = urlsplit(source).path if "://" in source else source
    name = re.split(r"[\\/]", path.rstrip("/\\"))[-1]
    name = unquote(name)
    stem = name.rsplit(".", 1)[0] if "." in name else name
    return stem or "Untitled"


def _group_sections(blocks: Sequence[RawBlock]) -> list[_Section]:
    sections: list[_Section] = []
    current: _Section | None = None

    for block in blocks:
        if block.block_type == "heading":
            # The heading itself is carried as breadcrumb, not as content.
            current = None
            continue
        if current is None or block.heading_path != current.heading_path:
            current = _Section(
                heading_path=list(block.heading_path),
                blocks=[],
                index=len(sections),
            )
            sections.append(current)
        current.blocks.append(block)
    return sections


def _build_units(blocks: Sequence[RawBlock], max_tokens: int) -> list[_Unit]:
    units: list[_Unit] = []
    order = 0

    for block_id, block in enumerate(blocks):
        if block.block_type == "paragraph":
            for sentence in split_sentences(block.text):
                for piece in _fit_text(sentence, max_tokens):
                    units.append(
                        _Unit(
                            order=order,
                            text=piece,
                            tokens=count_tokens(piece),
                            page=block.page,
                            block_type=block.block_type,
                            block_id=block_id,
                            kind="sentence" if piece == sentence else "word",
                        )
                    )
                    order += 1
        elif block.block_type == "list":
            for line in block.text.splitlines():
                if not line.strip():
                    continue
                for piece in _fit_text(line, max_tokens):
                    units.append(
                        _Unit(
                            order=order,
                            text=piece,
                            tokens=count_tokens(piece),
                            page=block.page,
                            block_type=block.block_type,
                            block_id=block_id,
                            kind="list_item" if piece == line else "word",
                        )
                    )
                    order += 1
        elif block.block_type == "table":
            pieces = split_markdown_table(block.text, max_tokens) or [block.text]
            order = _append_atomic_units(units, block, block_id, pieces, "table", order)
        elif block.block_type == "code":
            pieces = split_code(block.text, max_tokens) or [block.text]
            order = _append_atomic_units(units, block, block_id, pieces, "code", order)
        # Heading blocks are represented by heading_path on their content.

    return units


def _append_atomic_units(
    units: list[_Unit],
    block: RawBlock,
    block_id: int,
    pieces: Sequence[str],
    kind: Literal["table", "code"],
    order: int,
) -> int:
    count = len(pieces)
    for index, piece in enumerate(pieces):
        units.append(
            _Unit(
                order=order,
                text=piece,
                tokens=count_tokens(piece),
                page=block.page,
                block_type=block.block_type,
                block_id=block_id,
                kind=kind,
                part_index=index if count > 1 else None,
                part_count=count if count > 1 else None,
            )
        )
        order += 1
    return order


def _fit_text(text: str, max_tokens: int) -> list[str]:
    if count_tokens(text) <= max_tokens:
        return [text]
    return split_text_by_tokens(text, max_tokens)


def _refine_units(units: Sequence[_Unit], max_tokens: int) -> list[_Unit]:
    """Re-split parent units so child chunks can respect the smaller budget."""

    refined: list[_Unit] = []
    order = 0
    for unit in units:
        if unit.tokens <= max_tokens:
            refined.append(replace(unit, order=order))
            order += 1
            continue

        if unit.kind == "table":
            pieces = split_markdown_table(unit.text, max_tokens) or [unit.text]
        elif unit.kind == "code":
            pieces = split_code(unit.text, max_tokens) or [unit.text]
        else:
            pieces = split_text_by_tokens(unit.text, max_tokens)

        count = len(pieces)
        for index, piece in enumerate(pieces):
            atomic = unit.kind in _ATOMIC_KINDS
            refined.append(
                _Unit(
                    order=order,
                    text=piece,
                    tokens=count_tokens(piece),
                    page=unit.page,
                    block_type=unit.block_type,
                    block_id=unit.block_id,
                    kind=unit.kind if atomic else "word",
                    part_index=index if atomic and count > 1 else None,
                    part_count=count if atomic and count > 1 else None,
                )
            )
            order += 1
    return refined


def _pack_units(
    units: Sequence[_Unit],
    section: _Section,
    chunk_size: int,
    overlap: int,
) -> list[_Plan]:
    plans: list[_Plan] = []
    current: list[_Unit] = []
    current_tokens = 0
    has_new = False

    def flush() -> None:
        nonlocal current, current_tokens, has_new
        if current and has_new:
            plans.append(_Plan(list(current), section.heading_path, section.index))
        current = []
        current_tokens = 0
        has_new = False

    for unit in units:
        if unit.kind in _ATOMIC_KINDS:
            flush()
            plans.append(_Plan([unit], section.heading_path, section.index))
            continue

        if unit.tokens > chunk_size:
            flush()
            for piece in split_text_by_tokens(unit.text, chunk_size):
                plans.append(
                    _Plan(
                        [
                            replace(
                                unit,
                                text=piece,
                                tokens=count_tokens(piece),
                                kind="word",
                            )
                        ],
                        section.heading_path,
                        section.index,
                    )
                )
            continue

        if current_tokens + unit.tokens <= chunk_size:
            current.append(unit)
            current_tokens += unit.tokens
            has_new = True
            continue

        flush()
        carry: list[_Unit] = []
        if plans and plans[-1].units and plans[-1].units[-1].kind not in _ATOMIC_KINDS:
            carry = _overlap_tail(plans[-1].units, overlap)
        current = list(carry)
        current_tokens = sum(item.tokens for item in current)
        has_new = False
        if current_tokens + unit.tokens > chunk_size:
            current = []
            current_tokens = 0
        current.append(unit)
        current_tokens += unit.tokens
        has_new = True

    flush()
    return plans


def _overlap_tail(units: Sequence[_Unit], overlap: int) -> list[_Unit]:
    if overlap <= 0:
        return []
    tail: list[_Unit] = []
    tokens = 0
    for unit in reversed(units):
        if unit.kind in _ATOMIC_KINDS:
            break
        if unit.tokens > overlap or tokens + unit.tokens > overlap:
            break
        tail.append(unit)
        tokens += unit.tokens
        if tokens >= overlap:
            break
    return list(reversed(tail))


def _merge_small(plans: list[_Plan], min_tokens: int) -> list[_Plan]:
    if min_tokens <= 0 or len(plans) <= 1:
        return plans

    result = list(plans)
    index = 0
    while index < len(result) and len(result) > 1:
        if _plan_tokens(result[index].units) >= min_tokens:
            index += 1
            continue
        if index > 0:
            result[index - 1] = _combine(result[index - 1], result[index])
            result.pop(index)
            index = max(0, index - 1)
        else:
            result[1] = _combine(result[0], result[1])
            result.pop(0)
            index = 0
    return result


def _combine(left: _Plan, right: _Plan) -> _Plan:
    seen = {unit.order for unit in left.units}
    units = list(left.units)
    units.extend(unit for unit in right.units if unit.order not in seen)
    return _Plan(units, left.heading_path, left.section_index)


def _plan_tokens(units: Sequence[_Unit]) -> int:
    return count_tokens(_render_units(units))


def _render_units(units: Sequence[_Unit]) -> str:
    parts: list[str] = []
    previous: _Unit | None = None
    for unit in units:
        if previous is not None:
            same_block = unit.block_id == previous.block_id
            separator = " " if same_block and unit.block_type == "paragraph" else "\n"
            parts.append(separator)
        parts.append(unit.text)
        previous = unit
    return "".join(parts).strip()


def _embed_text(heading_path: Sequence[str], text: str, separator: str) -> str:
    breadcrumb = separator.join(part.strip() for part in heading_path if part.strip())
    return f"{breadcrumb}: {text}" if breadcrumb else text


class _Emitter:
    def __init__(
        self,
        *,
        settings: ChunkingSettings,
        doc_id: str,
        doc_title: str,
        source: str,
        mime_type: str,
    ) -> None:
        self.settings = settings
        self.doc_id = doc_id
        self.doc_title = doc_title
        self.source = source
        self.mime_type = mime_type
        self.chunks: list[Chunk] = []

    def emit(
        self,
        plan: _Plan,
        *,
        role: _ChunkRole,
        parent_id: str | None = None,
        parent_index: int | None = None,
    ) -> Chunk:
        text = _render_units(plan.units)
        embed_text = _embed_text(plan.heading_path, text, self.settings.breadcrumb_separator)
        pages = [unit.page for unit in plan.units]
        index = len(self.chunks)
        metadata: dict[str, Any] = {
            "source": self.source,
            "mime_type": self.mime_type,
            "chunk_role": role,
            "section_index": plan.section_index,
            "block_types": sorted({unit.block_type for unit in plan.units}),
            "embed_token_count": count_tokens(embed_text),
        }
        if parent_index is not None:
            metadata["parent_chunk_index"] = parent_index
        self._add_part_metadata(metadata, plan)

        # Qdrant point IDs must be UUIDs or unsigned integers.  A deterministic
        # UUID keeps re-ingestion idempotent and can be used directly as the
        # point ID in Module 3.
        chunk_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"hybrid-rag:chunk:{self.doc_id}:{role}:{index}",
            )
        )
        chunk = Chunk(
            chunk_id=chunk_id,
            doc_id=self.doc_id,
            doc_title=self.doc_title,
            page_start=min(pages),
            page_end=max(pages),
            heading_path=list(plan.heading_path),
            text=text,
            embed_text=embed_text,
            token_count=count_tokens(text),
            chunk_index=index,
            parent_id=parent_id,
            metadata=metadata,
        )
        self.chunks.append(chunk)
        return chunk

    @staticmethod
    def _add_part_metadata(metadata: dict[str, Any], plan: _Plan) -> None:
        for kind, prefix in (("table", "table"), ("code", "code")):
            parts = [
                unit
                for unit in plan.units
                if unit.kind == kind and unit.part_index is not None and unit.part_count is not None
            ]
            if parts:
                first = parts[0]
                metadata[f"{prefix}_part"] = (first.part_index or 0) + 1
                metadata[f"{prefix}_parts"] = first.part_count
