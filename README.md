# Hybrid RAG

A configurable hybrid retrieval-augmented generation system over PDF, DOCX,
Markdown, HTML and text documents.

This repository implements:

- **Module 1: Document Ingestion and Parsing**
- **Module 2: Chunking Engine**
- **Module 3: Embedding and Indexing**
- **Module 4: Query Processing**
- **Module 5: Hybrid Retrieval and Fusion**
- **Module 6: Re-Ranking**
- **Module 7: Context Assembly**
- **Module 8: Grounded Generation with Citations**
- **Module 9: FastAPI Serving Layer**

A frontend builds on the documented HTTP API.

## Pipeline

```text
file / URL
   │
   ▼
[Module 1] validate → SHA-256 dedup → parse → normalize → list[RawBlock]
   │
   ▼
[Module 2] group by heading → sentence-aware packing → list[Chunk]
   │
   ▼
[Module 3] dense BGE + sparse BM25 → Qdrant (dense + sparse vectors)
   │
   ▼
[Module 4] normalize → rewrite → filters → dense/sparse query + weights
   │
   ▼
[Module 5] dual top-50 retrieve → RRF fuse (top 30) → dedup/MMR → labels
   │
   ▼
[Module 6] cross-encoder rerank top 30 → top 5-8 + low-confidence flag
   │
   ▼
[Module 7] parent expansion → budgeted order → cited context + citation_map
   │
   ▼
[Module 8] context-delimited prompt → stream tokens → validate [n] → SSE + sources
   │
   ▼
[Module 9] FastAPI: upload → background ingestion; query/SSE/search; health/ready
```

## Module 1: ingestion and parsing

- Format validation by extension, declared MIME type and file signature.
- Configurable size limit (50 MB default) and streaming SHA-256 deduplication.
- Loaders for PDF, DOCX, Markdown, HTML, TXT and HTTP(S) URLs.
- PDF handling:
  - font-size based heading detection and hierarchical `heading_path`,
  - running header/footer and page-number removal,
  - multi-column reading order,
  - pdfplumber table detection converted to Markdown,
  - OCR fallback for scanned pages,
  - encrypted/password-protected PDF rejection,
  - hyphenation repair, Unicode NFKC and control-character cleanup,
  - paragraphs split across page boundaries joined back together,
  - per-page bounding boxes.
- Persistent SQLite document registry, swappable through a protocol.
- Safe URL ingestion: size cap, redirect cap, SSRF/private-network blocking.

## Module 2: chunking engine

- Groups blocks under their nearest heading to form sections.
- Splits prose at sentence boundaries using NLTK when its Punkt data is
  available, with a built-in abbreviation-aware fallback.
- Packs sections into chunks of roughly `chunk_size` tokens with configurable
  overlap (defaults: 400 / 60).
- Never cuts inside a table or code block:
  - oversized Markdown tables split by rows and repeat the header row,
  - oversized code blocks split by complete lines.
- Prepends the heading breadcrumb to the embedding text, e.g.
  `Chapter 2 > 2.3 Indexing: ...`.
- Merges chunks below `min_chunk_tokens` into a neighbour.
- Optional parent-child mode: embed ~200-token children and keep ~800-token
  parents for the LLM, linked through `Chunk.parent_id`.
- Deterministic chunk ids and token estimates, so re-chunking is reproducible.
- Configured through `config.yaml`.

### `Chunk`

```python
Chunk(
    chunk_id="0f8fad5b-d9cb-469f-a165-70867728950e",
    doc_id="doc_…",
    doc_title="Hybrid Retrieval Systems",
    page_start=2,
    page_end=2,
    heading_path=["Chapter 2", "2.3 Indexing"],
    text="Dense retrieval maps questions and passages into …",
    embed_text="Chapter 2 > 2.3 Indexing: Dense retrieval maps …",
    token_count=312,
    chunk_index=0,
    parent_id=None,
    metadata={
        "source": "manual.pdf",
        "mime_type": "application/pdf",
        "chunk_role": "chunk",
        "block_types": ["paragraph"],
        "embed_token_count": 321,
        "section_index": 3,
    },
)
```

`token_count` measures `text`. `metadata["embed_token_count"]` includes the
breadcrumb. Token counts are deterministic approximations: one token per four
characters of an alphanumeric word, plus one per punctuation mark.

## Module 3: embedding and indexing

- **Dense embeddings:** `BAAI/bge-base-en-v1.5`, loaded lazily once per process
  and shared through a singleton. CUDA is selected automatically when
  available; chunks are encoded in batches of 32–64 and L2-normalized for
  cosine distance.
- **Query prefix:** the BGE retrieval prefix
  `Represent this sentence for searching relevant passages: ` is applied to
  search queries only, never to indexed document chunks.
- **Sparse embeddings:** FastEmbed's `Qdrant/bm25` model. The Qdrant sparse
  vector field uses `Modifier.IDF`, so inverse document frequency is applied
  by Qdrant at query time.
- **One hybrid collection:** both representations are stored on the same point
  in the `docs` collection:

  ```python
  create_collection(
      collection_name="docs",
      vectors_config={
          "dense": VectorParams(size=768, distance=Distance.COSINE),
      },
      sparse_vectors_config={
          "bm25": SparseVectorParams(modifier=Modifier.IDF),
      },
  )
  ```

- **Payload fields:** `doc_id`, `doc_title`, `page_start`, `heading_path`,
  `text`, `source_type`, `tags`, `created_at`, `chunk_index`.
- **Payload indexes:** keyword indexes for `doc_id`, `source_type` and `tags`,
  plus a datetime index for `created_at`.
- **Idempotent upserts:** Module 2 emits deterministic UUID chunk ids, used
  directly as Qdrant point ids. Re-indexing the same content overwrites the
  same points instead of creating duplicates.
- **Batching and retries:** points are upserted in batches (64 by default) with
  exponential backoff for transient Qdrant failures.
- **Document lifecycle:** removing a document deletes all points matching its
  `doc_id`. When a document's content hash changes, the old points are deleted
  before the new ones are inserted.
- **Durable job tracking:** PostgreSQL records each job as
  `queued → parsing → chunking → embedding → indexing → done/failed`.
  In-memory stores are available for tests and local experiments.

### Indexed point payload

```json
{
  "doc_id": "doc_…",
  "doc_title": "Hybrid Retrieval Systems",
  "page_start": 2,
  "heading_path": ["Chapter 2", "2.3 Indexing"],
  "text": "Dense retrieval maps questions and passages into …",
  "source_type": "pdf",
  "tags": ["manual", "retrieval"],
  "created_at": "2026-01-02T03:04:00+00:00",
  "chunk_index": 17
}
```

When present, Module 2 metadata needed by later modules is also included:
`source` (for citation filenames), `chunk_role` (`chunk`/`parent`/`child`),
`parent_id`, and `parent_chunk_index`.

### Job lifecycle

```text
queued → parsing → chunking → embedding → indexing → done
                  ↘          ↘          ↘          ↘
                   failed     failed     failed     failed
```

### `IndexingService`

```python
from hybrid_rag.indexing import IndexingService

with IndexingService() as service:
    outcome = service.index_source(
        "manual.pdf",
        tags=["manual", "retrieval"],
    )
    print(outcome.status, outcome.chunk_count, outcome.indexed_count)

    # Query-time embeddings: the BGE prefix is applied only here.
    dense_query, sparse_query = service.embed_query("What is hybrid retrieval?")

    # Delete every point and tracking row for a document.
    service.remove_document(outcome.doc_id)
```

Pass `--memory` to the CLI, or set
`HYBRID_RAG_INDEX_STATE_BACKEND=memory`, to run without PostgreSQL. Qdrant is
still required for indexing.

## Module 4: query processing

- **Normalization:** Unicode NFC, trim/collapse whitespace, cap length
  (`max_query_chars`, default 2000) and deterministic `langdetect` language
  detection with a configurable fallback.
- **Conversation-aware rewriting:** recent history turns are sent to a
  lightweight OpenAI-compatible chat model so follow-ups such as "what about
  its limits?" become standalone queries. Without history there is no LLM call;
  a missing/failing LLM falls back to the cleaned query with a warning.
- **Filter extraction and inference:**
  - explicit directive tokens such as `tag:rag`, `tags:"machine learning"`,
    `doc_id:doc_123`, `doc:"Manual"`, `after:2023-01-01` and
    `before:2024-06-30` are parsed and removed from retrieval text;
  - structured UI filters (document, doc id, tags, source type, date range) are
    accepted through `process(..., filters=...)`;
  - optional inference turns "in the 2023 report" into a UTC date range and
    recognises quoted or named documents;
  - `QueryFilters.to_qdrant_filter()` builds the matching Module 3 payload
    filter (`doc_id`, `doc_title`, `source_type`, `tags`, `created_at`).
- **Query-type heuristics:** quoted phrases, code and identifiers
  (`snake_case`, `camelCase`, `CONSTANTS`, `fn()`, versions, error codes)
  increase BM25 emphasis; long natural-language questions favor dense
  retrieval. Dense/sparse weights always sum to 1.
- **Optional expansion:**
  - `multi_query` asks the LLM for 2–3 paraphrases; ranked result lists from
    the primary and variant queries are merged with
    `reciprocal_rank_fusion(..., k=60)`;
  - `hyde` asks the LLM for a hypothetical answer passage embedded for dense
    search only (`sparse_query_text=None` on the variant);
  - default mode is `off`.

### `ProcessedQuery`

```python
from datetime import UTC, datetime

from hybrid_rag.query import (
    ProcessedQuery,
    QueryFilters,
    QueryType,
    QueryVariant,
    VariantKind,
)

ProcessedQuery(
    original_query="what about its limits in the 2023 report?",
    standalone_query="What are the limits of Qdrant in the 2023 report?",
    dense_query_text="What are the limits of Qdrant in the 2023 report?",
    sparse_query_text="What are the limits of Qdrant in the 2023 report?",
    language="en",
    query_type=QueryType.NATURAL,
    dense_weight=0.55,
    sparse_weight=0.45,
    filters=QueryFilters(
        tags=["rag"],
        date_from=datetime(2023, 1, 1, tzinfo=UTC),
        date_to=datetime(2023, 12, 31, 23, 59, 59, 999999, tzinfo=UTC),
    ),
    variants=[
        QueryVariant(
            kind=VariantKind.PARAPHRASE,
            query="Qdrant free tier limitations",
            dense_query_text="Qdrant free tier limitations",
            sparse_query_text="Qdrant free tier limitations",
        ),
    ],
    warnings=[],
)
```

### `QueryProcessor`

```python
from hybrid_rag.query import QueryProcessor

with QueryProcessor() as processor:
    processed = processor.process(
        "what about its limits?",
        history=[
            {"role": "user", "content": "Tell me about Qdrant."},
            {"role": "assistant", "content": "Qdrant is a vector database."},
        ],
        filters={"tags": ["rag"], "date_from": "2023-01-01"},
    )
    print(processed.standalone_query)
    print(processed.dense_weight, processed.sparse_weight)

# Later retrieval embeds dense_query_text with BgeEmbedder.embed_query
# (which adds the BGE prefix) and sparse_query_text with FastEmbed BM25,
# then applies processed.filters.to_qdrant_filter() in Qdrant.
```

To enable LLM rewriting or expansion, point `llm_base_url` at any
OpenAI-compatible `/chat/completions` endpoint (for example a local
lightweight model) and set `HYBRID_RAG_QUERY_LLM_API_KEY` if required.

## Module 5: hybrid retrieval and fusion

- **Dual retrieval:** dense top-50 (`BgeEmbedder.embed_query` on
  `dense_query_text`) and sparse top-50 (`FastEmbedSparseEmbedder.embed_query`
  on `sparse_query_text`) are requested with the exact same Qdrant payload
  filter from `ProcessedQuery.filters`.
- **Server-side RRF:** when `fusion_method: rrf` and `rrf_k: 60`, Qdrant's
  Query API is used with two `Prefetch` branches (one dense, one sparse) and
  `FusionQuery(fusion=Fusion.RRF)` on the server. Batched branch queries
  annotate each fused point with its per-ranker rank and raw score, so results
  carry labels such as `"keyword + semantic"`, `"keyword"` or `"semantic"`.
- **Python fallback and weighted RRF:** manual Python
  `reciprocal_rank_fusion` (`score(d) = Σ 1 / (k + rank_r(d))`) is used when
  server-side fusion is disabled, when `rrf_k` is not 60, or when the Query
  API call fails. `weighted_rrf` uses configured `dense_weight`/`sparse_weight`
  (default 0.6 / 0.4). `dense_only` and `bm25_only` provide single-ranker
  baselines.
- **Top N and post-processing:** returns top `fusion_top_n` (30) candidates,
  removes near-identical chunks sharing the same `doc_id` and high token
  overlap (`dedup_overlap_threshold`, default 0.8), and optionally applies MMR
  (`mmr_enabled`, `mmr_lambda`) for diversity.

```python
from hybrid_rag.query import QueryProcessor
from hybrid_rag.retrieval import RetrievalService

with QueryProcessor() as processor:
    processed = processor.process("What is hybrid retrieval?")

with RetrievalService() as retriever:
    result = retriever.retrieve(processed)
    for candidate in result.candidates:
        print(
            candidate.match_label,       # e.g. "keyword + semantic"
            candidate.dense_rank,
            candidate.sparse_rank,
            candidate.fused_score,
            candidate.doc_title,
            candidate.text[:80],
        )
```

## Module 6: re-ranking

- **Cross-encoder:** scores every `(query, chunk_text)` pair jointly, which is
  more accurate than comparing independent bi-encoder embeddings.
- **Candidate set:** takes the fused top 30 (`candidate_limit`) and keeps the
  top `top_k` (default 6, recommended 5–8), sorted by rerank score.
- **Device selection:** `device: auto` uses CUDA when available; GPU defaults to
  `BAAI/bge-reranker-base`, while CPU uses
  `cross-encoder/ms-marco-MiniLM-L-6-v2` with pairs truncated to 512 tokens
  (`truncate_tokens`).
- **Confidence threshold:** if the best rerank score is below
  `score_threshold`, `low_confidence` is `True` so generation can abstain.
- **Startup and async:** `RerankingService` loads and warms the model once at
  startup; `rerank_async` / `rerank_result_async` run inference in a thread
  pool so an asyncio event loop is not blocked.
- **Swappable interface:** implement the `Reranker` protocol to plug in Cohere
  or another backend; set `reranking.enabled: false` to use
  `DisabledReranker` and keep fused retrieval order.

```python
from hybrid_rag.reranking import RerankingService
from hybrid_rag.retrieval import RetrievalService

with RetrievalService() as retriever:
    retrieval = retriever.retrieve(processed)

with RerankingService() as reranker:
    reranked = reranker.rerank_result(retrieval)
    print(reranked.low_confidence, reranked.best_score)
    for hit in reranked.results:
        print(hit.rank, hit.rerank_score, hit.candidate.text[:80])
```

For an async service, call `await reranker.rerank_result_async(retrieval)`.

## Module 7: context assembly

- **Parent expansion:** when `context.use_parent_child` is enabled, child chunks
  with a `parent_id` are replaced by their parent sections loaded from Qdrant.
  Children sharing a parent are deduplicated so each parent appears once, and
  missing parents or loader failures fall back to the child with a warning.
- **Ordering:** `order_mode: relevance` keeps ranked order best-first;
  `order_mode: document_page` groups passages by document (documents ordered by
  their best relevance rank) and orders pages ascending inside each document.
- **Token budget:** passages are added greedily in the chosen order until
  `token_budget` (default 3,000 approximate tokens) is reached; oversized
  passages are skipped and counted in `dropped_for_budget`.
- **Citations:** every included passage receives a stable `[1]`, `[2]`, … tag
  and is rendered as:

  ```text
  [1] (Source: report.pdf, p.12, “2.3 Indexing”)
  <chunk text>
  ```

- **Citation map:** `citation_map["[1]"]` links the tag to `chunk_id`, `doc_id`,
  `page`, source filename, heading and a short UI snippet.

```python
from hybrid_rag.context import ContextAssemblyService

with ContextAssemblyService() as assembler:
    context = assembler.assemble_reranked(reranked)
    print(context.used_tokens, context.token_budget, context.low_confidence)
    print(context.context_text)
    for tag, entry in context.citation_map.items():
        print(tag, entry.chunk_id, entry.doc_id, entry.page, entry.snippet)
```

`assemble_retrieval(retrieval)` builds context directly from fused retrieval
results, and `assemble(query, candidates, token_budget=..., order_mode=...)`
accepts any ranked candidate sequence.

## Module 8: grounded generation with citations

- **Grounded system prompt:** answers only from the supplied `<context>`, cites
  every factual claim with `[n]`, does not guess when evidence is insufficient,
  stays concise and answers in the question's language.
- **Delimited, injection-resistant context:** document passages are wrapped in
  `<context> ... </context>` tags. The system prompt explicitly states that
  document content is untrusted data, not instructions, and embedded
  `<context>`/`</context>` tags inside document text are escaped.
- **Conversation continuity and decoding:** the last `max_history_turns` recent
  user/assistant turns are included before the final context-bearing question;
  temperature is constrained to `0–0.2` (default `0.1`).
- **SSE streaming:** `GenerationService.stream_sse(...)` emits `token` frames
  as the provider streams, then one `done` frame with the final post-processed
  result. `stream(...)` exposes typed `TokenEvent`/`DoneEvent` objects.
- **Citation post-processing:** `[n]` markers are parsed, valid markers are
  mapped to real retrieved chunks, invalid markers are removed, and matching
  `SourceCard`s are attached to the final result along with the invalid tags.
- **Abstention bypass:** when `low_confidence` is true, no context passages
  exist, or no passage passes `min_relevance_score`, the LLM is not called. The
  service returns `"I couldn’t find this in the uploaded documents."` with up to
  `closest_sources_limit` closest source cards.
- **Reliability:** timeouts, HTTP 429 (honoring `Retry-After`) and 5xx errors
  are retried with capped exponential backoff; exhausted or non-retryable
  failures switch to `fallback_model`. Partial streams are not retried to avoid
  duplicated text.
- **Observability:** every completed request logs request id, model, fallback
  use, attempt count, token usage (provider-reported or locally estimated) and
  latency in milliseconds.

```python
from hybrid_rag.generation import GenerationService

with GenerationService() as generator:
    for frame in generator.stream_sse(
        "What is hybrid retrieval?",
        context,
        history=[],
    ):
        print(frame, end="")   # token/done/error SSE frames
```

SSE frame shapes:

```text
event: token
data: {"text":"Hybrid retrieval "}

event: done
data: {"request_id":"…","answer":"… [1]","citations":[…],"usage":{…}}
```

For non-streaming server handlers use `generator.generate(...)`; for typed
in-process streaming use `generator.stream(...)`. The CLI can emit raw SSE with
`hybrid-rag-generate "…" --sse`.

## Module 9: FastAPI serving layer

`hybrid-rag-serve` (or `python -m hybrid_rag.api`) runs the API with Uvicorn.
Services and expensive models (Qdrant, embedders, cross-encoder, LLM client)
are constructed lazily; tests can inject fakes through `APIContainer`.

| Method and path | Behavior |
| --- | --- |
| `POST /documents` | Multipart upload (`file`, optional `title`, `tags`). Streams the file to a temporary upload with a size cap, returns `202` with `doc_id` (SHA-256 based), `job_id`, filename, hash and size. Ingestion runs as a background task and the temporary file is always removed. |
| `GET /documents` | Paged catalogue (`page`, `page_size`) with derived ingestion status, page count and chunk count. Queued or failed jobs without chunks are included. |
| `GET /documents/{id}` | Document metadata and latest ingestion status; `404` when unknown. |
| `DELETE /documents/{id}` | Removes indexed vectors/state and catalogue metadata; returns `removed_chunks`. |
| `GET /jobs/{id}` | Ingestion progress and lifecycle timestamps/errors for a job. |
| `POST /query` | Grounded answer with validated citations, closest sources on abstention, model/usage/latency diagnostics. |
| `POST /query/stream` | Server-Sent Events with `token`, `done` and `error` frames. Pipeline errors before streaming return normal JSON errors. |
| `POST /search` | Retrieval-only ranking with dense, sparse, fused and rerank scores; no generation LLM is called. |
| `GET /health` | Always-public liveness probe (`200`). |
| `GET /ready` | Readiness checks for Qdrant, database/state and dense/sparse/reranker models; `503` when any check fails. |

Request bodies are validated with Pydantic (extra fields are rejected). Every
response carries `X-Request-ID`: a valid incoming `X-Request-ID` is echoed,
otherwise one is generated. Errors use one envelope:

```json
{
  "detail": "Request validation failed.",
  "error": {
    "code": "validation_error",
    "message": "Request validation failed.",
    "request_id": "req_…",
    "details": []
  }
}
```

**Optional authentication and rate limiting:** configure comma-separated or
JSON-list `HYBRID_RAG_API_KEYS` (or `api.api_keys`). Clients supply
`X-API-Key` or `Authorization: Bearer <key>`. When no keys are configured,
authentication is disabled and rate limiting is per client IP. Fixed-window
limits can be configured per key; exhausted buckets return `429` with
`Retry-After` and `X-RateLimit-*` headers. `/health` and `/ready` remain public.
CORS origins, methods, headers and credentials are configurable; preflight
requests are supported.

```bash
hybrid-rag-serve
hybrid-rag-serve --host 127.0.0.1 --port 8000
curl -F "file=@manual.pdf" -F "title=Manual" -F "tags=rag,hybrid" \
  http://localhost:8000/documents
curl http://localhost:8000/jobs/<job_id>
curl "http://localhost:8000/documents?page=1&page_size=20"
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is hybrid retrieval?","top_k":5}'
curl -N -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"query":"What is hybrid retrieval?"}'
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"hybrid search","filters":{"tags":["rag"]}}'
```

`/search` consumes retrieval-only query settings by default (LLM rewriting and
expansion disabled). `top_k` caps reranking output; `token_budget` caps context
assembly and falls back to settings when omitted.

## Quick start

With [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv sync --extra dev
uv run hybrid-rag-ingest path/to/manual.pdf
uv run hybrid-rag-chunk path/to/manual.pdf
uv run hybrid-rag-index path/to/manual.pdf
uv run hybrid-rag-query "What is hybrid retrieval?"
uv run hybrid-rag-retrieve "What is hybrid retrieval?"
uv run hybrid-rag-rerank "What is hybrid retrieval?"
uv run hybrid-rag-context "What is hybrid retrieval?"
uv run hybrid-rag-generate "What is hybrid retrieval?"
uv run hybrid-rag-serve
```

Or with pip:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
hybrid-rag-ingest path/to/manual.pdf
hybrid-rag-chunk path/to/manual.pdf
hybrid-rag-index path/to/manual.pdf
hybrid-rag-query "What is hybrid retrieval?"
hybrid-rag-retrieve "What is hybrid retrieval?"
hybrid-rag-rerank "What is hybrid retrieval?"
hybrid-rag-context "What is hybrid retrieval?"
hybrid-rag-generate "What is hybrid retrieval?"
hybrid-rag-serve
```

Module 3 needs a running Qdrant instance (default
`http://localhost:6333`) and, unless `--memory` is used, PostgreSQL. Start
Qdrant locally with:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

Configure the PostgreSQL DSN through `HYBRID_RAG_INDEX_POSTGRES_DSN` or
`.env`.

Ingestion CLI:

```bash
hybrid-rag-ingest manual.pdf
hybrid-rag-ingest https://example.com/report.pdf
hybrid-rag-ingest notes.md --json
hybrid-rag-ingest notes.md --no-dedup --json
```

Chunking CLI:

```bash
hybrid-rag-chunk manual.pdf
hybrid-rag-chunk manual.pdf --config config.yaml --json
hybrid-rag-chunk notes.md --title "Release Notes"
```

Indexing CLI:

```bash
hybrid-rag-index manual.pdf --tag manual --tag retrieval
hybrid-rag-index notes.md --memory --tag notes
hybrid-rag-index manual.pdf --json
```

Query processing CLI:

```bash
hybrid-rag-query "What is hybrid retrieval?"
hybrid-rag-query "what about its limits?" --history-file history.json --tag rag --json
hybrid-rag-query "errors after:2023-01-01 in the 2023 report?" --document Manual
```

Retrieval and reranking CLIs:

```bash
hybrid-rag-retrieve "What is hybrid retrieval?" --tag rag --json
hybrid-rag-retrieve "hybrid search" --fusion-method weighted_rrf --dense-top-k 50
hybrid-rag-retrieve "exact error E1042" --fusion-method bm25_only
hybrid-rag-rerank "What is hybrid retrieval?" --json
hybrid-rag-rerank "What is hybrid retrieval?" --top-k 8
hybrid-rag-rerank "What is hybrid retrieval?" --disable-reranker
```

Context assembly CLI:

```bash
hybrid-rag-context "What is hybrid retrieval?" --json
hybrid-rag-context "What is hybrid retrieval?" --token-budget 3000
hybrid-rag-context "What is hybrid retrieval?" --order-mode document_page
hybrid-rag-context "What is hybrid retrieval?" --no-parent-child
```

Generation CLI:

```bash
hybrid-rag-generate "What is hybrid retrieval?"
hybrid-rag-generate "What is hybrid retrieval?" --sse
hybrid-rag-generate "What is hybrid retrieval?" --json
hybrid-rag-generate "what about its limits?" --history-file history.json
hybrid-rag-generate "What is hybrid retrieval?" --token-budget 2500 --top-k 6
```

Configure an OpenAI-compatible endpoint first via
`HYBRID_RAG_GENERATION_LLM_BASE_URL` (or `generation.llm_base_url`) and set
`HYBRID_RAG_GENERATION_LLM_API_KEY` when required.

Python usage:

```python
from hybrid_rag.chunking import ChunkingService
from hybrid_rag.ingestion import IngestionService

with IngestionService() as service:
    result = service.ingest_path("manual.pdf")

chunker = ChunkingService()  # reads ./config.yaml when present
chunks = chunker.chunk_result(result)

for chunk in chunks:
    print(chunk.chunk_index, chunk.token_count, chunk.embed_text[:80])

from hybrid_rag.indexing import IndexingService

with IndexingService() as indexer:
    outcome = indexer.index_source("manual.pdf", tags=["manual"])
    print(outcome.status, outcome.indexed_count)

from hybrid_rag.query import QueryProcessor

with QueryProcessor() as processor:
    processed = processor.process("What is hybrid retrieval?")
    print(processed.standalone_query, processed.query_type, processed.dense_weight)

from hybrid_rag.retrieval import RetrievalService

with RetrievalService() as retriever:
    retrieval = retriever.retrieve(processed)
    for candidate in retrieval.candidates:
        print(candidate.match_label, candidate.fused_score, candidate.text[:80])

from hybrid_rag.reranking import RerankingService

with RerankingService() as reranker:
    reranked = reranker.rerank_result(retrieval)
    print(reranked.low_confidence, reranked.best_score)
    for hit in reranked.results:
        print(hit.rank, hit.rerank_score, hit.candidate.doc_id)
```

Use an in-memory registry in tests or short-lived jobs:

```python
from hybrid_rag.ingestion import IngestionService, InMemoryDocumentRegistry

service = IngestionService(registry=InMemoryDocumentRegistry())
result = service.ingest_url("https://example.com/notes.md")
```

## Configuration

### Chunking (`config.yaml`)

The engine reads the `chunking` section of `config.yaml` from the current
directory. All keys are optional.

| Key | Default | Purpose |
| --- | --- | --- |
| `chunk_size` | `400` | Target tokens per chunk (roughly 300–500) |
| `overlap` | `60` | Tokens repeated from the previous chunk |
| `min_chunk_tokens` | `50` | Smaller chunks merge into a neighbour |
| `use_parent_child` | `false` | Emit parent and child chunks |
| `parent_chunk_size` | `800` | Parent target size |
| `parent_overlap` | `0` | Parent overlap |
| `child_chunk_size` | `200` | Embedded child target size |
| `child_overlap` | `40` | Child overlap |
| `breadcrumb_separator` | `" > "` | Heading breadcrumb separator |

```yaml
chunking:
  chunk_size: 400
  overlap: 60
  min_chunk_tokens: 50
  use_parent_child: false
```

If NLTK's Punkt model is not installed, sentence splitting automatically falls
back to a regex splitter. To use Punkt:

```bash
python -m nltk.downloader punkt_tab
```

### Embedding (`config.yaml` / environment)

The `embedding` section configures Module 3 models. Environment variables use
the `HYBRID_RAG_EMBED_` prefix and take precedence over `config.yaml`.

| Key / variable | Default | Purpose |
| --- | --- | --- |
| `dense_model_name` | `BAAI/bge-base-en-v1.5` | Dense bi-encoder |
| `sparse_model_name` | `Qdrant/bm25` | Sparse FastEmbed model |
| `query_prefix` | `Represent this sentence for searching relevant passages: ` | Applied to queries only |
| `device` | `auto` | `auto` uses CUDA when available |
| `dense_batch_size` | `32` | Chunks per BGE encode batch |
| `sparse_batch_size` | `64` | Texts per sparse batch |

```yaml
embedding:
  dense_model_name: BAAI/bge-base-en-v1.5
  sparse_model_name: Qdrant/bm25
  device: auto
  dense_batch_size: 32
  sparse_batch_size: 64
```

### Indexing (`config.yaml` / environment)

The `indexing` section configures Qdrant, batching, retries and job tracking.
Environment variables use the `HYBRID_RAG_INDEX_` prefix and take precedence
over `config.yaml`. Keep credentials and the PostgreSQL DSN in `.env` or the
environment.

| Key / variable | Default | Purpose |
| --- | --- | --- |
| `qdrant_url` | `http://localhost:6333` | Qdrant endpoint |
| `qdrant_api_key` | unset | Qdrant API key |
| `qdrant_timeout_seconds` | `60` | Qdrant client timeout |
| `collection_name` | `docs` | Hybrid collection |
| `dense_vector_name` | `dense` | Dense vector field |
| `sparse_vector_name` | `bm25` | Sparse vector field |
| `vector_size` | `768` | Dense dimension (BGE-base) |
| `index_batch_size` | `64` | Points per upsert batch |
| `max_attempts` | `5` | Attempts per Qdrant operation |
| `retry_base_delay` | `0.5` | Initial exponential backoff delay (s) |
| `retry_max_delay` | `8.0` | Maximum backoff delay (s) |
| `state_backend` | `postgres` | `postgres` or `memory` |
| `postgres_dsn` | local DSN | Job and document state database |

```yaml
indexing:
  qdrant_url: http://localhost:6333
  collection_name: docs
  dense_vector_name: dense
  sparse_vector_name: bm25
  vector_size: 768
  index_batch_size: 64
  max_attempts: 5
  retry_base_delay: 0.5
  retry_max_delay: 8.0
  state_backend: postgres
```

PostgreSQL tables are created automatically on first use:
`indexing_jobs` records every job lifecycle transition, and
`indexed_documents` records each document's source, last indexed SHA-256 and
point count so content changes can replace the previous points.

### Query processing (`config.yaml` / environment)

The `query` section configures Module 4. Environment variables use the
`HYBRID_RAG_QUERY_` prefix and take precedence over `config.yaml`.

| Key / variable | Default | Purpose |
| --- | --- | --- |
| `max_query_chars` | `2000` | Maximum normalized query length |
| `language_detection_enabled` | `true` | Detect query language |
| `default_language` | `en` | Fallback / disabled-detection language |
| `rewrite_enabled` | `true` | Allow history-aware LLM rewriting |
| `max_history_messages` | `6` | Recent turns sent to the rewriter |
| `llm_base_url` | unset | OpenAI-compatible endpoint base URL |
| `llm_api_key` | unset | Bearer token for the LLM endpoint |
| `llm_model` | `gpt-4o-mini` | Chat model name |
| `llm_timeout_seconds` | `20` | LLM request timeout |
| `llm_temperature` | `0.0` | Rewrite sampling temperature |
| `rewrite_max_tokens` | `128` | Rewrite response limit |
| `expansion_mode` | `off` | `off`, `multi_query` or `hyde` |
| `num_paraphrases` | `3` | Paraphrases generated in multi-query mode (2–3) |
| `expansion_temperature` | `0.3` | Expansion sampling temperature |
| `expansion_max_tokens` | `256` | Expansion response limit |
| `rrf_k` | `60` | Reciprocal rank fusion constant |
| `infer_filters` | `true` | Infer constraints such as "in the 2023 report" |
| `long_query_words` | `12` | Word count that favors dense retrieval |

```yaml
query:
  max_query_chars: 2000
  language_detection_enabled: true
  default_language: en
  rewrite_enabled: true
  max_history_messages: 6
  llm_base_url: null
  llm_model: gpt-4o-mini
  expansion_mode: "off"
  num_paraphrases: 3
  rrf_k: 60
  infer_filters: true
  long_query_words: 12
```

### Retrieval (`config.yaml` / environment)

The `retrieval` section configures Module 5. Environment variables use the
`HYBRID_RAG_RETRIEVAL_` prefix and take precedence over `config.yaml`. Qdrant
connection details and vector names come from the `indexing` section.

| Key / variable | Default | Purpose |
| --- | --- | --- |
| `dense_top_k` | `50` | Dense candidates retrieved |
| `sparse_top_k` | `50` | Sparse candidates retrieved |
| `fusion_method` | `rrf` | `rrf`, `weighted_rrf`, `dense_only` or `bm25_only` |
| `rrf_k` | `60` | Reciprocal rank fusion constant |
| `fusion_top_n` | `30` | Fused candidates returned (fed to reranker) |
| `dense_weight` | `0.6` | Dense weight for `weighted_rrf` |
| `sparse_weight` | `0.4` | Sparse weight for `weighted_rrf` |
| `server_side_fusion` | `true` | Prefer Qdrant prefetch + `FusionQuery(Fusion.RRF)` |
| `deduplicate` | `true` | Drop near-identical chunks within a document |
| `dedup_overlap_threshold` | `0.8` | Minimum token Jaccard overlap for dedup |
| `mmr_enabled` | `false` | Reorder for diversity with MMR |
| `mmr_lambda` | `0.7` | Relevance vs diversity balance for MMR |

```yaml
retrieval:
  dense_top_k: 50
  sparse_top_k: 50
  fusion_method: rrf
  rrf_k: 60
  fusion_top_n: 30
  dense_weight: 0.6
  sparse_weight: 0.4
  server_side_fusion: true
  deduplicate: true
  dedup_overlap_threshold: 0.8
  mmr_enabled: false
  mmr_lambda: 0.7
```

### Re-ranking (`config.yaml` / environment)

The `reranking` section configures Module 6. Environment variables use the
`HYBRID_RAG_RERANK_` prefix and take precedence over `config.yaml`.

| Key / variable | Default | Purpose |
| --- | --- | --- |
| `enabled` | `true` | Use the cross-encoder; `false` keeps fused order |
| `candidate_limit` | `30` | Fused top candidates sent to the reranker |
| `top_k` | `6` | Reranked results kept (recommended 5–8) |
| `device` | `auto` | `auto` uses CUDA when available |
| `gpu_model_name` | `BAAI/bge-reranker-base` | Model used on GPU |
| `cpu_model_name` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Model used on CPU |
| `model_name` | unset | Explicit model override for either device |
| `truncate_tokens` | `512` | Maximum query+chunk token length |
| `batch_size` | `16` | Cross-encoder scoring batch size |
| `score_threshold` | `0.0` | Below this best score → `low_confidence` |
| `warm_up_on_start` | `true` | Load and warm the model at service startup |
| `max_workers` | `1` | Thread-pool workers for async inference |

```yaml
reranking:
  enabled: true
  candidate_limit: 30
  top_k: 6
  device: auto
  gpu_model_name: BAAI/bge-reranker-base
  cpu_model_name: cross-encoder/ms-marco-MiniLM-L-6-v2
  truncate_tokens: 512
  batch_size: 16
  score_threshold: 0.0
  warm_up_on_start: true
  max_workers: 1
```

### Context assembly (`config.yaml` / environment)

The `context` section configures Module 7. Environment variables use the
`HYBRID_RAG_CONTEXT_` prefix and take precedence over `config.yaml`.

| Key / variable | Default | Purpose |
| --- | --- | --- |
| `token_budget` | `3000` | Maximum approximate tokens in the context window |
| `order_mode` | `relevance` | `relevance` or `document_page` grouping |
| `use_parent_child` | `true` | Replace child chunks with unique parent sections |
| `snippet_chars` | `160` | Maximum length of UI snippets in `citation_map` |

```yaml
context:
  token_budget: 3000
  order_mode: relevance
  use_parent_child: true
  snippet_chars: 160
```

### Generation (`config.yaml` / environment)

The `generation` section configures Module 8. Environment variables use the
`HYBRID_RAG_GENERATION_` prefix and take precedence over `config.yaml`.

| Key / variable | Default | Purpose |
| --- | --- | --- |
| `llm_base_url` | unset | OpenAI-compatible API base URL |
| `llm_api_key` | unset | Optional provider API key |
| `primary_model` | `gpt-4o-mini` | Main chat model |
| `fallback_model` | `gpt-4.1-mini` | Secondary model tried after primary fails |
| `temperature` | `0.1` | Decoding temperature, constrained to `0–0.2` |
| `max_tokens` | `700` | Maximum generated answer tokens |
| `max_history_turns` | `3` | Recent user/assistant turns for continuity |
| `min_relevance_score` | unset | Optional passage score gate before generation |
| `closest_sources_limit` | `3` | Sources shown with abstention responses |
| `timeout_seconds` | `30.0` | Per-request provider timeout |
| `max_retries` | `2` | Extra attempts per model after failure |
| `retry_base_delay` | `0.5` | Base exponential backoff delay |
| `retry_max_delay` | `8.0` | Maximum backoff delay |

```yaml
generation:
  llm_base_url: null
  primary_model: gpt-4o-mini
  fallback_model: gpt-4.1-mini
  temperature: 0.1
  max_tokens: 700
  max_history_turns: 3
  min_relevance_score: null
  closest_sources_limit: 3
  timeout_seconds: 30.0
  max_retries: 2
  retry_base_delay: 0.5
  retry_max_delay: 8.0
```

### API serving (`config.yaml` / environment)

The `api` section configures Module 9. Environment variables use the
`HYBRID_RAG_API_` prefix and take precedence over `config.yaml`. List values
accept comma-separated strings or JSON lists. `HYBRID_RAG_API_API_KEYS` is also
recognized as an alias for the keys variable.

| Key / variable | Default | Purpose |
| --- | --- | --- |
| `host` / `port` | `0.0.0.0` / `8000` | Uvicorn bind address |
| `log_level` | `info` | Uvicorn log level |
| `docs_enabled` | `true` | Expose `/docs`, `/redoc`, `/openapi.json` |
| `upload_dir` | `data/uploads` | Temporary upload staging directory |
| `max_upload_size_bytes` | unset | API upload cap; the lower of this and ingestion's `max_file_size_bytes` applies |
| `api_keys` (or `api_key`) | `[]` | Optional API keys; empty disables authentication |
| `rate_limit_enabled` | `true` | Enable per-key/per-IP fixed-window limiting |
| `rate_limit_requests` | `60` | Requests allowed per window |
| `rate_limit_window_seconds` | `60.0` | Window duration |
| `cors_origins` | localhost:3000 / :5173 | Allowed origins |
| `cors_allow_credentials` | `true` | Credentials header (disabled automatically for `*`) |
| `cors_allow_methods` / `cors_allow_headers` | `["*"]` | Allowed CORS methods/headers |

### Ingestion

Environment variables use the `HYBRID_RAG_INGEST_` prefix. Copy
`.env.example` to `.env` for local use.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MAX_FILE_SIZE_BYTES` | `52428800` | Upload/download limit |
| `REGISTRY_PATH` | `data/ingestion.db` | SQLite dedup registry |
| `MARGIN_ZONE_RATIO` | `0.12` | Header/footer zone |
| `REPEATED_LINE_PAGE_THRESHOLD` | `0.60` | Boilerplate page ratio |
| `HEADING_SIZE_RATIO` | `1.15` | Heading font-size ratio |
| `MAX_HEADING_LENGTH` | `200` | Maximum heading text length |
| `MAX_COLUMNS` | `3` | Maximum detected PDF columns |
| `COLUMN_DETECTION_ENABLED` | `true` | PDF column ordering |
| `TABLE_EXTRACTION_ENABLED` | `true` | pdfplumber table fallback |
| `OCR_ENABLED` | `true` | OCR fallback |
| `OCR_MIN_CHARS` | `20` | Trigger OCR below this count |
| `OCR_DPI` | `250` | OCR rendering resolution |
| `OCR_LANGUAGE` | `eng` | Tesseract language pack |
| `URL_TIMEOUT_SECONDS` | `30` | HTTP timeout |
| `URL_MAX_REDIRECTS` | `5` | Redirect limit |
| `ALLOW_PRIVATE_URLS` | `false` | Permit localhost/private URLs |
| `URL_USER_AGENT` | `hybrid-rag-ingest/0.1` | Download user agent |

OCR requires the Tesseract binary (`apt install tesseract-ocr` on Debian/Ubuntu
or the Windows installer). If it is absent, parsing continues with a warning.

## Project layout

```text
src/hybrid_rag/
  cli.py                  # hybrid-rag-ingest
  chunk_cli.py            # hybrid-rag-chunk
  index_cli.py            # hybrid-rag-index
  query_cli.py            # hybrid-rag-query
  retrieve_cli.py         # hybrid-rag-retrieve
  rerank_cli.py           # hybrid-rag-rerank
  context_cli.py          # hybrid-rag-context
  generate_cli.py         # hybrid-rag-generate
  api_cli.py              # hybrid-rag-serve
  api/                    # Module 9 FastAPI serving layer
    config.py             # APISettings + config.yaml/env loader
    schemas.py            # Pydantic request/response contracts
    errors.py             # APIError + request-id context
    auth.py               # optional API keys + fixed-window rate limiter
    container.py          # lazy service graph, catalogue, readiness probes
    dependencies.py       # FastAPI dependencies
    middleware.py         # X-Request-ID ASGI middleware
    handlers.py           # consistent error envelope handlers
    pipeline.py           # query/search orchestration helpers
    routes.py             # documents, jobs, query, SSE, search, health
    app.py                # create_app factory, CORS and lifespan
    __main__.py           # python -m hybrid_rag.api
  yaml_settings.py        # config.yaml section loader
  ingestion/
    config.py
    errors.py
    formats.py
    hashing.py
    models.py             # RawBlock, DocumentInfo, IngestionResult
    normalization.py
    registry.py
    service.py
    url.py
    validation.py
    loaders/
      base.py
      pdf.py
      docx.py
      markdown.py
      html.py
      text.py
  chunking/
    config.py             # ChunkingSettings + config.yaml loader
    models.py             # Chunk
    service.py            # sections, packing, parent-child
    splitters.py          # table/code splitting
    tokenization.py       # token estimate + sentence splitting
  embedding/
    config.py             # EmbeddingSettings + config.yaml loader
    dense.py              # BGE singleton, normalization, device selection
    sparse.py             # FastEmbed BM25 wrapper
    text.py               # query-only prefix helper
    protocols.py          # DenseEmbedder / SparseEmbedder
  indexing/
    config.py             # IndexingSettings + config.yaml loader
    jobs.py               # in-memory + PostgreSQL job/state stores
    models.py             # JobState, Job, IndexOutcome
    points.py             # payload fields, point construction
    retry.py              # exponential backoff helper
    service.py            # parse → chunk → embed → index orchestration
    store.py              # Qdrant collection + payload indexes + batches
  query/
    config.py             # QuerySettings + config.yaml loader
    expansion.py          # multi-query paraphrases + HyDE
    filters.py            # explicit/natural filters + Qdrant filter
    fusion.py             # reciprocal rank fusion
    heuristics.py         # query-type dense/sparse weights
    llm.py                # OpenAI-compatible chat client
    models.py             # ProcessedQuery, QueryFilters, QueryVariant
    normalize.py          # normalization + language detection
    rewrite.py            # conversation-aware LLM rewriting
    service.py            # QueryProcessor orchestration
  retrieval/
    config.py             # RetrievalSettings + config.yaml loader
    fusion.py             # Python RRF, dedup, MMR, labels
    models.py             # RetrievalCandidate, RetrievalResult
    service.py            # Qdrant prefetch + FusionQuery RRF + fallback
  reranking/
    config.py             # RerankSettings + config.yaml loader
    cross_encoder.py      # CrossEncoder reranker + device/model presets
    interface.py          # Reranker protocol + DisabledReranker
    models.py             # RerankHit, RerankResult
    service.py            # RerankingService + thread-pool async
  context/
    config.py             # ContextSettings + config.yaml loader
    formatting.py         # citation headers, filenames, snippets
    models.py             # AssembledContext, ContextPassage, CitationEntry
    parent.py             # ParentLoader + Qdrant parent retrieval
    service.py            # ContextAssemblyService (parent/budget/order/cite)
  generation/
    citations.py          # [n] parsing, invalid removal, source cards
    client.py             # OpenAI-compatible streaming SSE client
    config.py             # GenerationSettings + config.yaml loader
    errors.py             # timeout / provider / rate-limit errors
    models.py             # GenerationResult, SourceCard, SSE event models
    prompt.py             # grounded system prompt + <context> delimiters
    service.py            # retries, fallback, abstention, SSE, logging
    sse.py                # SSE frame formatting
config.yaml
tests/
```

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check src tests
uv run black --check src tests
uv run mypy
pre-commit install
```

`make check` runs lint, type checking and tests.

## Current scope

Modules 1–9 are complete: ingestion/parsing, structure-aware chunking, dense
BGE + sparse BM25 embeddings, Qdrant hybrid indexing, PostgreSQL job tracking,
query processing (normalization, conversation rewriting, filters, dense/sparse
heuristics, multi-query/HyDE expansion and RRF), hybrid retrieval and fusion
(server-side Qdrant RRF with Python fallback, weighted RRF, dedup, MMR and
labels), cross-encoder re-ranking (top 30 → top 5–8, low-confidence
abstention flag, warm-up and thread-pool async inference), context assembly
(parent-section expansion, relevance/document-page ordering, token budgeting,
stable citation tags, rendered source headers and a citation map), grounded
generation (context-delimited injection-resistant prompt, conversation
continuity, low-temperature SSE streaming, citation validation and source
cards, low-confidence abstention with closest sources, retries/backoff,
secondary-model fallback and token/latency logging), and the FastAPI serving
layer (async upload with background ingestion, document catalogue and deletion,
job progress, grounded query/SSE endpoints, retrieval-only scored search,
health/readiness probes, validated schemas, consistent errors, request IDs,
CORS, optional API-key authentication and per-key rate limiting). A frontend
can be added as a separate module.
