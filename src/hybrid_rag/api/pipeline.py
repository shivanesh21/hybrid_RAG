"""Pipeline helpers used by query, streaming and search endpoints."""

from __future__ import annotations

from hybrid_rag.api.container import APIContainer
from hybrid_rag.api.schemas import (
    QueryRequest,
    QueryResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from hybrid_rag.context.models import AssembledContext
from hybrid_rag.generation.models import ChatMessage as GenerationChatMessage
from hybrid_rag.generation.models import GenerationResult
from hybrid_rag.reranking.models import RerankResult
from hybrid_rag.retrieval.models import RetrievalResult


def _query_history(request: QueryRequest) -> list[dict[str, str]]:
    return [{"role": turn.role, "content": turn.content} for turn in request.history]


def _generation_history(request: QueryRequest) -> list[GenerationChatMessage]:
    return [GenerationChatMessage(role=turn.role, content=turn.content) for turn in request.history]


def _rerank(
    container: APIContainer,
    retrieval: RetrievalResult,
    *,
    top_k: int | None,
) -> RerankResult:
    if top_k is None:
        return container.reranking.rerank_result(retrieval)
    return container.reranking.rerank_result(retrieval, top_k=top_k)


def _assemble(
    container: APIContainer,
    reranked: RerankResult,
    *,
    token_budget: int | None,
) -> AssembledContext:
    if token_budget is None:
        return container.context.assemble_reranked(reranked)
    return container.context.assemble_reranked(reranked, token_budget=token_budget)


def execute_query(
    container: APIContainer,
    request: QueryRequest,
    *,
    request_id: str,
) -> GenerationResult:
    """Run query processing → retrieval → rerank → context → generation."""

    processed = container.query_processor.process(
        request.query,
        history=_query_history(request),
        filters=request.filters,
    )
    retrieval = container.retrieval.retrieve(processed)
    reranked = _rerank(container, retrieval, top_k=request.top_k)
    assembled = _assemble(container, reranked, token_budget=request.token_budget)
    return container.generation.generate(
        request.query,
        assembled,
        history=_generation_history(request),
        request_id=request_id,
    )


def prepare_streaming_context(
    container: APIContainer,
    request: QueryRequest,
    *,
    request_id: str,
) -> tuple[AssembledContext, list[GenerationChatMessage]]:
    """Run the non-generative pipeline stages before opening an SSE stream."""

    processed = container.query_processor.process(
        request.query,
        history=_query_history(request),
        filters=request.filters,
    )
    retrieval = container.retrieval.retrieve(processed)
    reranked = _rerank(container, retrieval, top_k=request.top_k)
    assembled = _assemble(container, reranked, token_budget=request.token_budget)
    return assembled, _generation_history(request)


def to_query_response(result: GenerationResult) -> QueryResponse:
    sources = result.citations if result.citations else result.closest_sources
    return QueryResponse(
        request_id=result.request_id,
        question=result.question,
        answer=result.answer,
        sources=list(sources),
        citations=list(result.citations),
        closest_sources=list(result.closest_sources),
        invalid_citation_tags=list(result.invalid_citation_tags),
        abstained=result.abstained,
        low_confidence=result.low_confidence,
        model=result.model,
        fallback_used=result.fallback_used,
        attempts=result.attempts,
        usage=result.usage,
        latency_ms=result.latency_ms,
        warnings=list(result.warnings),
    )


def execute_search(container: APIContainer, request: SearchRequest) -> SearchResponse:
    """Run retrieval-only search (no generation LLM) with per-stage scores."""

    processed = container.search_query_processor.process(
        request.query,
        filters=request.filters,
    )
    retrieval = container.retrieval.retrieve(processed)
    reranked = _rerank(container, retrieval, top_k=request.top_k)

    hits: list[SearchHit] = []
    for index, rerank_hit in enumerate(reranked.results, start=1):
        candidate = rerank_hit.candidate
        rank = rerank_hit.rank or index
        hits.append(
            SearchHit(
                point_id=candidate.point_id,
                chunk_id=candidate.point_id,
                text=candidate.text,
                doc_id=candidate.doc_id,
                doc_title=candidate.doc_title,
                source=candidate.source,
                page=candidate.page_start,
                page_start=candidate.page_start,
                heading_path=list(candidate.heading_path),
                tags=list(candidate.tags),
                chunk_index=candidate.chunk_index,
                dense_score=candidate.dense_score,
                sparse_score=candidate.sparse_score,
                dense_rank=candidate.dense_rank,
                sparse_rank=candidate.sparse_rank,
                fused_score=candidate.fused_score,
                rerank_score=rerank_hit.rerank_score,
                rerank_rank=rerank_hit.rank,
                rank=rank,
                labels=list(candidate.labels),
                scores={
                    "dense_score": candidate.dense_score,
                    "sparse_score": candidate.sparse_score,
                    "fused_score": candidate.fused_score,
                    "rerank_score": rerank_hit.rerank_score,
                },
            )
        )

    warnings: list[str] = []
    seen: set[str] = set()
    for warning in [*retrieval.warnings, *reranked.warnings]:
        if warning not in seen:
            seen.add(warning)
            warnings.append(warning)

    return SearchResponse(
        query=request.query,
        results=hits,
        total=len(hits),
        dense_count=retrieval.dense_count,
        sparse_count=retrieval.sparse_count,
        fusion_method=retrieval.fusion_method,
        rrf_k=retrieval.rrf_k,
        server_side_fusion=retrieval.server_side_fusion,
        deduplicated=retrieval.deduplicated,
        mmr_applied=retrieval.mmr_applied,
        reranker=reranked.reranker,
        model_name=reranked.model_name,
        best_score=reranked.best_score,
        low_confidence=reranked.low_confidence,
        warnings=warnings,
    )
