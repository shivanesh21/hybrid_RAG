"""PDF loader with structure, layout, table and OCR support."""

# mypy: disable-error-code="no-untyped-call"

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # PyMuPDF >= 1.24 exposes the pymupdf namespace
    import pymupdf as fitz
except ImportError:  # pragma: no cover - compatibility with older installs
    import fitz  # type: ignore[import-untyped,no-redef]

import pdfplumber
import pytesseract  # type: ignore[import-untyped]
from PIL import Image

from hybrid_rag.ingestion.config import IngestionSettings
from hybrid_rag.ingestion.errors import DocumentParseError, EncryptedDocumentError
from hybrid_rag.ingestion.formats import DocumentFormat
from hybrid_rag.ingestion.loaders.base import BaseLoader
from hybrid_rag.ingestion.loaders.headings import HeadingTracker
from hybrid_rag.ingestion.models import BBox, RawBlock
from hybrid_rag.ingestion.normalization import (
    ends_sentence,
    join_lines,
    line_signature,
    looks_like_page_number,
    merge_continuation,
    rows_to_markdown,
    starts_continuation,
)

_LIST_MARKER_RE = re.compile(
    r"^\s*(?:[\u2022\u2023\u25e6\u2043\u2219\u00b7\u25aa\u25ab]|[-*+]\s+|\d{1,3}[.)]\s+|[a-zA-Z][.)]\s+)\S"
)
_MONO_FONT_TOKENS = ("mono", "courier", "consolas", "menlo", "lucida console", "source code")


@dataclass(slots=True)
class _Line:
    text: str
    bbox: BBox
    size: float
    bold: bool
    monospace: bool


@dataclass(slots=True)
class _Block:
    bbox: BBox
    lines: list[_Line] = field(default_factory=list)
    table_text: str = ""

    @property
    def is_table(self) -> bool:
        return bool(self.table_text)


@dataclass(slots=True)
class _FontStats:
    body_size: float
    heading_sizes: list[float]

    def heading_level(self, size: float, ratio: float) -> int | None:
        if size < self.body_size * ratio:
            return None
        if not self.heading_sizes:
            ratio_to_body = size / max(self.body_size, 1.0)
            if ratio_to_body >= 1.6:
                return 1
            if ratio_to_body >= 1.3:
                return 2
            return 3
        nearest = min(
            range(len(self.heading_sizes)),
            key=lambda index: abs(self.heading_sizes[index] - size),
        )
        return min(nearest + 1, 6)


def _weighted_median(values: list[tuple[float, int]]) -> float:
    total = sum(weight for _, weight in values)
    if total <= 0:
        return 11.0
    target = total / 2
    running = 0
    for value, weight in sorted(values):
        running += weight
        if running >= target:
            return value
    return sorted(values)[-1][0]


def _to_bbox(values: Any) -> BBox:
    x0, y0, x1, y1 = (float(value) for value in values)
    return (x0, y0, x1, y1)


def _union_bbox(boxes: list[BBox]) -> BBox:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _in_margin(bbox: BBox, page_height: float, ratio: float) -> bool:
    center_y = (bbox[1] + bbox[3]) / 2
    return center_y <= page_height * ratio or center_y >= page_height * (1 - ratio)


def _overlap_ratio(block: BBox, table: BBox) -> float:
    x0 = max(block[0], table[0])
    y0 = max(block[1], table[1])
    x1 = min(block[2], table[2])
    y1 = min(block[3], table[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    intersection = (x1 - x0) * (y1 - y0)
    block_area = max((block[2] - block[0]) * (block[3] - block[1]), 1.0)
    return intersection / block_area


def _font_is_bold(font_name: str, flags: int) -> bool:
    lowered = font_name.casefold()
    return bool(flags & 16) or any(
        token in lowered for token in ("bold", "black", "semibold", "demibold")
    )


def _font_is_mono(font_name: str, flags: int) -> bool:
    lowered = font_name.casefold()
    return bool(flags & 8) or any(token in lowered for token in _MONO_FONT_TOKENS)


def _span_metrics(
    spans: list[dict[str, Any]],
) -> tuple[str, float, bool, bool]:
    text_parts: list[str] = []
    sizes: list[tuple[float, int]] = []
    bold_chars = 0
    mono_chars = 0
    total_chars = 0

    for span in spans:
        text = str(span.get("text", ""))
        if not text:
            continue
        size = float(span.get("size", 0.0) or 0.0)
        if size <= 0:
            continue
        length = len(text)
        total_chars += length
        text_parts.append(text)
        sizes.append((size, length))

        font_name = str(span.get("font", ""))
        flags = int(span.get("flags", 0) or 0)
        if _font_is_bold(font_name, flags):
            bold_chars += length
        if _font_is_mono(font_name, flags):
            mono_chars += length

    text = "".join(text_parts)
    size = _weighted_median(sizes) if sizes else 0.0
    bold = total_chars > 0 and bold_chars / total_chars >= 0.5
    mono = total_chars > 0 and mono_chars / total_chars >= 0.6
    return text, size, bold, mono


def _extract_text_blocks(
    page: fitz.Page,
    page_number: int,
    settings: IngestionSettings,
    repeated_margin_signatures: set[str],
) -> list[_Block]:
    try:
        page_dict = page.get_text("dict", sort=False)
    except Exception as exc:  # pragma: no cover - defensive for damaged pages
        raise DocumentParseError(f"Could not read text on page {page_number}: {exc}") from exc

    blocks: list[_Block] = []
    page_height = page.rect.height
    margin_ratio = settings.margin_zone_ratio

    for raw_block in page_dict.get("blocks", []):
        if raw_block.get("type") != 0:
            continue
        for raw_line in raw_block.get("lines", []):
            text, size, bold, mono = _span_metrics(raw_line.get("spans", []))
            stripped = text.strip()
            if not stripped:
                continue

            bbox = _to_bbox(raw_line.get("bbox", raw_block["bbox"]))
            in_margin = _in_margin(bbox, page_height, margin_ratio)
            if in_margin:
                signature = line_signature(stripped)
                if signature in repeated_margin_signatures or looks_like_page_number(stripped):
                    continue

            line = _Line(
                text=stripped,
                bbox=bbox,
                size=size,
                bold=bold,
                monospace=mono,
            )
            # One block per line: PyMuPDF can group side-by-side text from
            # different columns into one block.  Layout ordering and
            # _merge_fragments reconstruct real paragraphs afterwards.
            blocks.append(_Block(bbox=bbox, lines=[line]))
    return blocks


def _extract_tables(
    plumber_page: pdfplumber.page.Page | None,
    page_number: int,
    loader: PDFLoader,
) -> list[_Block]:
    if plumber_page is None:
        return []

    try:
        tables = plumber_page.find_tables()
    except Exception as exc:
        loader.warn(f"Table detection failed on page {page_number}: {exc}")
        return []

    result: list[_Block] = []
    for table in tables:
        try:
            rows = table.extract()
            markdown = rows_to_markdown(rows)
        except Exception as exc:  # pragma: no cover - pdfplumber edge cases
            loader.warn(f"Table extraction failed on page {page_number}: {exc}")
            continue
        if not markdown:
            continue
        result.append(_Block(bbox=_to_bbox(table.bbox), table_text=markdown))
    return result


def _overlaps_table(block: _Block, tables: list[_Block]) -> bool:
    return any(_overlap_ratio(block.bbox, table.bbox) > 0.25 for table in tables)


def _detect_columns(
    blocks: list[_Block],
    page_width: float,
    max_columns: int,
    body_size: float,
) -> list[tuple[float, float]]:
    candidates = [
        block
        for block in blocks
        if not block.is_table
        # Blocks wider than half the page usually span a gutter (for example
        # a title or abstract above two columns) and would hide it.
        and 20 <= (block.bbox[2] - block.bbox[0]) <= page_width * 0.50
        and sum(len(line.text) for line in block.lines) >= 20
        # Headings can extend into a column gutter; only body text should
        # decide where the columns are.
        and _block_size(block) <= body_size * 1.15
    ]
    if len(candidates) < 4 or max_columns < 2:
        return []

    bin_width = max(1.0, page_width * 0.004)
    bin_count = max(1, math.ceil(page_width / bin_width))
    covered = [False] * bin_count

    for block in candidates:
        start = max(0, int(block.bbox[0] / bin_width))
        end = min(bin_count, math.ceil(block.bbox[2] / bin_width))
        for index in range(start, end):
            covered[index] = True

    first = next((index for index, value in enumerate(covered) if value), None)
    last = next(
        (index for index in range(len(covered) - 1, -1, -1) if covered[index]),
        None,
    )
    if first is None or last is None:
        return []

    min_gap_bins = max(2, math.ceil((page_width * 0.030) / bin_width))
    gaps: list[tuple[int, int]] = []
    index = first
    while index <= last:
        if covered[index]:
            index += 1
            continue
        gap_start = index
        while index <= last and not covered[index]:
            index += 1
        if index - gap_start >= min_gap_bins:
            gaps.append((gap_start, index))

    if not gaps or len(gaps) > max_columns - 1:
        return []

    boundaries: list[tuple[float, float]] = []
    band_start = first * bin_width
    for gap_start, gap_end in gaps:
        band_end = gap_start * bin_width
        boundaries.append((band_start, band_end))
        band_start = gap_end * bin_width
    boundaries.append((band_start, (last + 1) * bin_width))

    counts = []
    for low, high in boundaries:
        count = sum(1 for block in candidates if low <= (block.bbox[0] + block.bbox[2]) / 2 < high)
        counts.append(count)
    if any(count < 2 for count in counts):
        return []

    return boundaries


def _band_overlap(block: _Block, band: tuple[float, float]) -> float:
    return max(0.0, min(block.bbox[2], band[1]) - max(block.bbox[0], band[0]))


def _order_blocks(
    blocks: list[_Block],
    page_width: float,
    settings: IngestionSettings,
    body_size: float,
) -> list[_Block]:
    fallback = sorted(blocks, key=lambda block: (round(block.bbox[1], 1), block.bbox[0]))
    if not settings.column_detection_enabled or len(blocks) < 4:
        return fallback

    bands = _detect_columns(blocks, page_width, settings.max_columns, body_size)
    if len(bands) < 2:
        return fallback

    full_width: list[_Block] = []
    column_blocks: list[tuple[int, _Block]] = []

    for block in blocks:
        block_width = block.bbox[2] - block.bbox[0]
        overlaps = [
            index
            for index, band in enumerate(bands)
            if _band_overlap(block, band) > max(2.0, 0.15 * min(block_width, band[1] - band[0]))
        ]
        if block_width >= page_width * 0.70 or len(overlaps) >= 2:
            full_width.append(block)
        else:
            if overlaps:
                column = max(overlaps, key=lambda index: _band_overlap(block, bands[index]))
            else:
                center = (block.bbox[0] + block.bbox[2]) / 2
                column = min(
                    range(len(bands)),
                    key=lambda index: abs(center - (bands[index][0] + bands[index][1]) / 2),
                )
            column_blocks.append((column, block))

    if not full_width:
        result: list[_Block] = []
        for column in range(len(bands)):
            result.extend(
                sorted(
                    (block for index, block in column_blocks if index == column),
                    key=lambda block: (round(block.bbox[1], 1), block.bbox[0]),
                )
            )
        return result

    full_width.sort(key=lambda block: (round(block.bbox[1], 1), block.bbox[0]))
    centers = [(block.bbox[1] + block.bbox[3]) / 2 for block in full_width]
    buckets: list[list[tuple[int, _Block]]] = [[] for _ in range(len(full_width) + 1)]

    for column, block in column_blocks:
        center = (block.bbox[1] + block.bbox[3]) / 2
        bucket = 0
        while bucket < len(centers) and center > centers[bucket]:
            bucket += 1
        buckets[bucket].append((column, block))

    result = []
    for bucket_index, bucket_blocks in enumerate(buckets):
        for column in range(len(bands)):
            result.extend(
                sorted(
                    (block for index, block in bucket_blocks if index == column),
                    key=lambda block: (round(block.bbox[1], 1), block.bbox[0]),
                )
            )
        if bucket_index < len(full_width):
            result.append(full_width[bucket_index])
    return result


def _can_merge_fragments(previous: _Block, current: _Block) -> bool:
    """Whether two adjacent text blocks are really wrapped lines of one block."""

    if previous.is_table or current.is_table:
        return False
    previous_size = _block_size(previous)
    current_size = _block_size(current)
    if abs(previous_size - current_size) > max(0.6, previous_size * 0.06):
        return False

    previous_width = max(previous.bbox[2] - previous.bbox[0], 1.0)
    current_width = max(current.bbox[2] - current.bbox[0], 1.0)
    overlap = max(
        0.0,
        min(previous.bbox[2], current.bbox[2]) - max(previous.bbox[0], current.bbox[0]),
    )
    if overlap / min(previous_width, current_width) < 0.45:
        return False

    gap = current.bbox[1] - previous.bbox[3]
    max_gap = max(4.0, previous_size * 0.5)
    return -1.0 <= gap <= max_gap


def _merge_fragments(blocks: list[_Block]) -> list[_Block]:
    """Merge PDF line/paragraph fragments without crossing column boundaries."""

    merged: list[_Block] = []
    for block in blocks:
        if merged and _can_merge_fragments(merged[-1], block):
            previous = merged[-1]
            previous.lines.extend(block.lines)
            previous.lines.sort(key=lambda line: (round(line.bbox[1], 1), line.bbox[0]))
            previous.bbox = _union_bbox([previous.bbox, block.bbox])
            continue
        merged.append(block)
    return merged


def _is_list_block(block: _Block) -> bool:
    lines = [line.text.strip() for line in block.lines if line.text.strip()]
    if not lines:
        return False
    if _LIST_MARKER_RE.match(lines[0]):
        return True
    matched = sum(1 for line in lines if _LIST_MARKER_RE.match(line))
    return matched / len(lines) >= 0.5


def _is_code_block(block: _Block) -> bool:
    text_length = sum(len(line.text) for line in block.lines)
    mono_chars = sum(len(line.text) for line in block.lines if line.monospace)
    return text_length >= 20 and mono_chars / max(text_length, 1) >= 0.6


def _list_text(block: _Block) -> str:
    items: list[str] = []
    for line in block.lines:
        stripped = line.text.strip()
        if _LIST_MARKER_RE.match(stripped) or not items:
            items.append(stripped)
        else:
            items[-1] = f"{items[-1]} {stripped}"
    return "\n".join(items)


def _block_size(block: _Block) -> float:
    weighted = [(line.size, len(line.text)) for line in block.lines if line.size > 0]
    return _weighted_median(weighted) if weighted else 0.0


def _ocr_page(page: fitz.Page, settings: IngestionSettings, loader: PDFLoader) -> _Block | None:
    if not settings.ocr_enabled:
        return None
    if loader._ocr_unavailable:
        return None

    try:
        pixmap = page.get_pixmap(dpi=settings.ocr_dpi, colorspace=fitz.csRGB, alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        text = pytesseract.image_to_string(image, lang=settings.ocr_language)
    except pytesseract.TesseractNotFoundError:
        loader._ocr_unavailable = True
        loader.warn("OCR skipped: the Tesseract executable is not installed.")
        return None
    except Exception as exc:
        loader.warn(f"OCR failed on page {page.number + 1}: {exc}")
        return None

    text = text.strip()
    if len(text) < 3:
        return None
    lines = [
        _Line(
            text=line.strip(),
            bbox=_to_bbox(page.rect),
            size=0.0,
            bold=False,
            monospace=False,
        )
        for line in text.splitlines()
        if line.strip()
    ]
    if not lines:
        return None
    loader.warn(f"Page {page.number + 1} was processed with OCR.")
    return _Block(bbox=_to_bbox(page.rect), lines=lines)


def _merge_cross_page_paragraphs(blocks: list[RawBlock]) -> list[RawBlock]:
    merged: list[RawBlock] = []
    for block in blocks:
        if merged:
            previous = merged[-1]
            previous_tail = previous.text.rstrip()
            if (
                previous.block_type == "paragraph"
                and block.block_type == "paragraph"
                and block.page == previous.page + 1
                and previous.heading_path == block.heading_path
                and not ends_sentence(previous.text)
                and (starts_continuation(block.text) or previous_tail.endswith(("-", ",", ";")))
            ):
                merged[-1] = previous.model_copy(
                    update={"text": merge_continuation(previous.text, block.text)}
                )
                continue
        merged.append(block)
    return merged


class PDFLoader(BaseLoader):
    format = DocumentFormat.PDF

    def __init__(
        self,
        doc_id: str,
        settings: IngestionSettings | None = None,
    ) -> None:
        super().__init__(doc_id, settings)
        self._ocr_unavailable = False

    def _profile_document(
        self,
        document: fitz.Document,
    ) -> tuple[_FontStats, set[str]]:
        weighted_sizes: list[tuple[float, int]] = []
        margin_pages: dict[str, set[int]] = {}
        page_count = document.page_count
        ratio = self.settings.margin_zone_ratio

        for page_number in range(page_count):
            page = document[page_number]
            try:
                page_dict = page.get_text("dict", sort=False)
            except Exception:
                continue

            page_height = page.rect.height
            for raw_block in page_dict.get("blocks", []):
                if raw_block.get("type") != 0:
                    continue
                for raw_line in raw_block.get("lines", []):
                    spans = raw_line.get("spans", [])
                    text, _, _, _ = _span_metrics(spans)
                    stripped = text.strip()
                    if not stripped:
                        continue
                    for span in spans:
                        span_text = str(span.get("text", ""))
                        size = float(span.get("size", 0.0) or 0.0)
                        if span_text and size > 0:
                            weighted_sizes.append((size, len(span_text)))
                    bbox = _to_bbox(raw_line.get("bbox", raw_block["bbox"]))
                    if _in_margin(bbox, page_height, ratio) and len(stripped) <= 120:
                        margin_pages.setdefault(line_signature(stripped), set()).add(page_number)

        body_size = _weighted_median(weighted_sizes) if weighted_sizes else 11.0
        body_size = max(body_size, 1.0)

        size_weights: dict[float, int] = {}
        for size, weight in weighted_sizes:
            key = round(size, 1)
            size_weights[key] = size_weights.get(key, 0) + weight

        heading_sizes: list[float] = []
        for size, weight in sorted(size_weights.items(), reverse=True):
            if size < body_size * self.settings.heading_size_ratio or weight < 3:
                continue
            if heading_sizes and abs(heading_sizes[-1] - size) < 0.75:
                continue
            heading_sizes.append(size)
            if len(heading_sizes) >= 6:
                break

        repeated = {
            signature
            for signature, pages in margin_pages.items()
            if page_count > 1
            and len(pages) / page_count > self.settings.repeated_line_page_threshold
        }
        return _FontStats(body_size=body_size, heading_sizes=heading_sizes), repeated

    def _load(self, path: Path) -> list[RawBlock]:
        try:
            document = fitz.open(path)
        except Exception as exc:
            raise DocumentParseError(f"Unable to open PDF: {exc}") from exc

        try:
            if document.needs_pass or document.is_encrypted:
                raise EncryptedDocumentError(
                    "Encrypted or password-protected PDFs are not supported. "
                    "Remove the password and try again."
                )

            self._page_count = document.page_count
            if document.page_count == 0:
                self.warn("Document contains no pages.")
                return []

            stats, repeated = self._profile_document(document)
            tracker = HeadingTracker()
            blocks: list[RawBlock] = []

            plumber_document: pdfplumber.pdf.PDF | None = None
            if self.settings.table_extraction_enabled:
                try:
                    plumber_document = pdfplumber.open(path)
                except Exception as exc:
                    self.warn(f"Table extraction disabled: {exc}")

            try:
                for page_index in range(document.page_count):
                    page = document[page_index]
                    plumber_page = None
                    if plumber_document is not None and page_index < len(plumber_document.pages):
                        plumber_page = plumber_document.pages[page_index]
                    try:
                        page_blocks = self._parse_page(
                            page, page_index + 1, stats, repeated, plumber_page, tracker
                        )
                    except Exception as exc:
                        self.warn(f"Page {page_index + 1} could not be fully parsed: {exc}")
                        continue
                    blocks.extend(page_blocks)
            finally:
                if plumber_document is not None:
                    plumber_document.close()

            blocks = _merge_cross_page_paragraphs(blocks)
            if not blocks:
                self.warn("Document contains no extractable text.")
            return blocks
        finally:
            document.close()

    def _parse_page(
        self,
        page: fitz.Page,
        page_number: int,
        stats: _FontStats,
        repeated: set[str],
        plumber_page: pdfplumber.page.Page | None,
        tracker: HeadingTracker,
    ) -> list[RawBlock]:
        text_blocks = _extract_text_blocks(page, page_number, self.settings, repeated)
        table_blocks = _extract_tables(plumber_page, page_number, self)

        if table_blocks:
            text_blocks = [
                block for block in text_blocks if not _overlaps_table(block, table_blocks)
            ]

        page_blocks = text_blocks + table_blocks
        raw_text = page.get_text("text", sort=False).strip()
        if len(raw_text) < self.settings.ocr_min_chars:
            ocr_block = _ocr_page(page, self.settings, self)
            if ocr_block is not None:
                # The embedded text layer is too thin to trust; OCR is the
                # authoritative text for this page.  Keep extracted tables.
                page_blocks = [*table_blocks, ocr_block]

        ordered = _order_blocks(
            page_blocks,
            page.rect.width,
            self.settings,
            body_size=stats.body_size,
        )
        ordered = _merge_fragments(ordered)
        result: list[RawBlock] = []

        for block in ordered:
            if block.is_table:
                result.append(
                    RawBlock(
                        doc_id=self.doc_id,
                        page=page_number,
                        block_type="table",
                        heading_path=tracker.current,
                        text=block.table_text,
                        bbox=block.bbox,
                    )
                )
                continue

            text = join_lines([line.text for line in block.lines])
            if not text:
                continue

            if _is_code_block(block):
                result.append(
                    RawBlock(
                        doc_id=self.doc_id,
                        page=page_number,
                        block_type="code",
                        heading_path=tracker.current,
                        text="\n".join(line.text for line in block.lines),
                        bbox=block.bbox,
                    )
                )
                continue

            level = stats.heading_level(_block_size(block), self.settings.heading_size_ratio)
            if level is not None and len(text) <= self.settings.max_heading_length:
                heading_path = tracker.update(level, text)
                result.append(
                    RawBlock(
                        doc_id=self.doc_id,
                        page=page_number,
                        block_type="heading",
                        heading_path=heading_path,
                        text=text,
                        bbox=block.bbox,
                    )
                )
                continue

            if _is_list_block(block):
                result.append(
                    RawBlock(
                        doc_id=self.doc_id,
                        page=page_number,
                        block_type="list",
                        heading_path=tracker.current,
                        text=_list_text(block),
                        bbox=block.bbox,
                    )
                )
                continue

            result.append(
                RawBlock(
                    doc_id=self.doc_id,
                    page=page_number,
                    block_type="paragraph",
                    heading_path=tracker.current,
                    text=text,
                    bbox=block.bbox,
                )
            )

        return result
