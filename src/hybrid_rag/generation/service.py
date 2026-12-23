"""Grounded generation service with retries, fallback, citations and SSE."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import httpx

from hybrid_rag.chunking.tokenization import count_tokens
from hybrid_rag.context.formatting import (
    heading_text,
    make_snippet,
    render_passage,
    source_filename,
)
from hybrid_rag.context.models import AssembledContext, CitationEntry, ContextPassage
from hybrid_rag.generation.citations import (
    CitationProcessingResult,
    process_citations,
    source_card_from_entry,
)
from hybrid_rag.generation.client import (
    OpenAICompatibleStreamClient,
    StreamingChatClient,
)
from hybrid_rag.generation.config import GenerationSettings, load_generation_settings
from hybrid_rag.generation.errors import (
    GenerationError,
    GenerationTimeoutError,
    ProviderError,
    RateLimitError,
)
from hybrid_rag.generation.models import (
    ChatMessage,
    DoneEvent,
    GenerationEvent,
    GenerationResult,
    SourceCard,
    TokenEvent,
    TokenUsage,
)
from hybrid_rag.generation.prompt import build_messages
from hybrid_rag.generation.sse import format_sse_event

logger = logging.getLogger("hybrid_rag.generation")


class GenerationService:
    """Generate grounded answers with validation, retries and model fallback."""

    def __init__(
        self,
        settings: GenerationSettings | None = None,
        *,
        config_path: str | Path | None = None,
        client: StreamingChatClient | None = None,
        sleeper: Callable[[float], None] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings or load_generation_settings(config_path)
        self._client = client
        self._owns_client = client is None
        self._sleep = sleeper or time.sleep
        self._clock = clock or time.perf_counter

    @property
    def client(self) -> StreamingChatClient:
        if self._client is None:
            if not self.settings.llm_base_url:
                raise GenerationError(
                    "generation.llm_base_url is not configured; set it in "
                    "config.yaml or HYBRID_RAG_GENERATION_LLM_BASE_URL."
                )
            self._client = OpenAICompatibleStreamClient(
                base_url=self.settings.llm_base_url,
                api_key=self.settings.llm_api_key,
                timeout_seconds=self.settings.timeout_seconds,
            )
        return self._client

    def generate(
        self,
        question: str,
        context: AssembledContext,
        *,
        history: Sequence[ChatMessage] = (),
        low_confidence: bool | None = None,
        request_id: str | None = None,
    ) -> GenerationResult:
        """Run the streaming pipeline to completion and return the final result."""

        for event in self.stream(
            question,
            context,
            history=history,
            low_confidence=low_confidence,
            request_id=request_id,
        ):
            if isinstance(event, DoneEvent):
                return event.result
        raise GenerationError("generation stream ended without a final result")

    def stream(
        self,
        question: str,
        context: AssembledContext,
        *,
        history: Sequence[ChatMessage] = (),
        low_confidence: bool | None = None,
        request_id: str | None = None,
    ) -> Iterator[GenerationEvent]:
        """Yield raw token deltas followed by one post-processed done event."""

        request_id = request_id or uuid.uuid4().hex
        started = self._clock()
        is_low_confidence = bool(low_confidence) or context.low_confidence is True

        effective_context, threshold_warnings = self._apply_score_threshold(context)
        abstain_reason: str | None = None
        if not context.passages:
            abstain_reason = "No retrieved chunks were available for generation."
        elif is_low_confidence:
            abstain_reason = "Retrieval confidence was below the threshold."
        elif effective_context is None:
            abstain_reason = "No retrieved chunks passed the relevance threshold."

        if abstain_reason is not None:
            warnings = [abstain_reason, *threshold_warnings]
            result = self._abstain_result(
                question=question,
                context=context,
                request_id=request_id,
                started=started,
                low_confidence=is_low_confidence or effective_context is None,
                warnings=warnings,
            )
            self._log_result(result)
            yield TokenEvent(text=result.answer)
            yield DoneEvent(result=result)
            return

        assert effective_context is not None
        messages = build_messages(
            question,
            effective_context,
            history=history,
            max_history_turns=self.settings.max_history_turns,
        )
        client = self.client
        models = self._model_sequence()
        prompt_estimate = sum(count_tokens(message.content) for message in messages)

        total_attempts = 0
        last_error: GenerationError | None = None

        for model_index, model in enumerate(models):
            for attempt in range(self.settings.max_retries + 1):
                total_attempts += 1
                emitted_text = False
                raw_parts: list[str] = []
                provider_usage: TokenUsage | None = None

                try:
                    iterator = iter(
                        client.stream_chat(
                            model=model,
                            messages=messages,
                            temperature=self.settings.temperature,
                            max_tokens=self.settings.max_tokens,
                        )
                    )
                    for delta in iterator:
                        if delta.usage is not None:
                            provider_usage = delta.usage
                        if delta.text:
                            emitted_text = True
                            raw_parts.append(delta.text)
                            yield TokenEvent(text=delta.text)

                    raw_answer = "".join(raw_parts)
                    if not raw_answer.strip():
                        raise ProviderError(
                            "LLM returned an empty response",
                            retryable=True,
                        )

                    result = self._build_result(
                        question=question,
                        context=effective_context,
                        raw_answer=raw_answer,
                        request_id=request_id,
                        started=started,
                        model=model,
                        fallback_used=model_index > 0,
                        attempts=total_attempts,
                        usage=provider_usage,
                        prompt_estimate=prompt_estimate,
                        warnings=threshold_warnings,
                    )
                    self._log_result(result)
                    yield DoneEvent(result=result)
                    return
                except Exception as exc:
                    error = self._normalize_error(exc)
                    last_error = error
                    if emitted_text:
                        self._log_failure(request_id, model, attempt + 1, error, retry_in=None)
                        raise GenerationError(
                            "Generative stream was interrupted after partial output: " f"{error}"
                        ) from error

                    has_retry = attempt < self.settings.max_retries
                    if self._is_retryable(error) and has_retry:
                        delay = self._backoff_delay(attempt, error)
                        self._log_failure(
                            request_id,
                            model,
                            attempt + 1,
                            error,
                            retry_in=delay,
                        )
                        if delay > 0:
                            self._sleep(delay)
                        continue

                    self._log_failure(
                        request_id,
                        model,
                        attempt + 1,
                        error,
                        retry_in=None,
                    )
                    break

        error_message = f"All LLM attempts failed: {last_error}"
        logger.error(
            "generation request failed request_id=%s attempts=%s error=%s",
            request_id,
            total_attempts,
            last_error,
        )
        raise GenerationError(error_message) from last_error

    def stream_sse(
        self,
        question: str,
        context: AssembledContext,
        *,
        history: Sequence[ChatMessage] = (),
        low_confidence: bool | None = None,
        request_id: str | None = None,
    ) -> Iterator[str]:
        """Yield Server-Sent Events (token/done, or error on failure)."""

        request_id = request_id or uuid.uuid4().hex
        try:
            for event in self.stream(
                question,
                context,
                history=history,
                low_confidence=low_confidence,
                request_id=request_id,
            ):
                if isinstance(event, TokenEvent):
                    yield format_sse_event("token", {"text": event.text})
                else:
                    yield format_sse_event(
                        "done",
                        event.result.model_dump(mode="json"),
                    )
        except Exception as exc:
            logger.error(
                "generation SSE failed request_id=%s error=%s",
                request_id,
                exc,
            )
            yield format_sse_event(
                "error",
                {"error": str(exc), "request_id": request_id},
            )

    def _model_sequence(self) -> list[str]:
        models = [self.settings.primary_model]
        fallback = self.settings.fallback_model
        if fallback and fallback not in models:
            models.append(fallback)
        return models

    def _apply_score_threshold(
        self,
        context: AssembledContext,
    ) -> tuple[AssembledContext | None, list[str]]:
        threshold = self.settings.min_relevance_score
        if threshold is None or not context.passages:
            return context, []

        retained = [
            passage
            for passage in context.passages
            if passage.relevance_score is not None and passage.relevance_score >= threshold
        ]
        if not retained:
            return None, []
        if len(retained) == len(context.passages):
            return context, []

        dropped = len(context.passages) - len(retained)
        warnings = [f"{dropped} passage(s) below min_relevance_score={threshold} were dropped."]
        return self._rebuild_context(context, retained), warnings

    def _rebuild_context(
        self,
        context: AssembledContext,
        retained: Sequence[ContextPassage],
    ) -> AssembledContext:
        passages: list[ContextPassage] = []
        citation_map: dict[str, CitationEntry] = {}
        rendered_parts: list[str] = []
        used_tokens = 0

        for index, passage in enumerate(retained, start=1):
            tag = f"[{index}]"
            heading = passage.heading or heading_text(passage.heading_path)
            filename = passage.source_filename or source_filename(
                passage.source,
                fallback_title=passage.doc_title,
                fallback_id=passage.doc_id or passage.chunk_id,
            )
            rendered = render_passage(
                tag=tag,
                filename=filename,
                page=passage.page,
                heading=heading,
                text=passage.text,
            )
            tokens = count_tokens(rendered)
            used_tokens += tokens
            rendered_parts.append(rendered)
            new_passage = passage.model_copy(
                update={
                    "tag": tag,
                    "citation_number": index,
                    "source_filename": filename,
                    "heading": heading,
                    "rendered": rendered,
                    "token_count": tokens,
                }
            )
            passages.append(new_passage)
            old_entry = context.citation_map.get(passage.tag)
            snippet = (
                old_entry.snippet if old_entry is not None else make_snippet(passage.text, 160)
            )
            citation_map[tag] = CitationEntry(
                tag=tag,
                chunk_id=passage.chunk_id,
                doc_id=passage.doc_id,
                page=passage.page,
                snippet=snippet,
                source_filename=filename,
                heading=heading,
            )

        return context.model_copy(
            update={
                "context_text": "\n\n".join(rendered_parts),
                "passages": passages,
                "citation_map": citation_map,
                "used_tokens": used_tokens,
                "remaining_tokens": max(0, context.token_budget - used_tokens),
            }
        )

    def _abstain_result(
        self,
        *,
        question: str,
        context: AssembledContext,
        request_id: str,
        started: float,
        low_confidence: bool,
        warnings: list[str],
    ) -> GenerationResult:
        latency_ms = max(0.0, (self._clock() - started) * 1000.0)
        return GenerationResult(
            request_id=request_id,
            question=question,
            answer=self.settings.abstain_message,
            raw_answer="",
            citations=[],
            closest_sources=self._closest_sources(context),
            invalid_citation_tags=[],
            abstained=True,
            low_confidence=low_confidence,
            model=None,
            fallback_used=False,
            attempts=0,
            usage=TokenUsage(),
            latency_ms=latency_ms,
            warnings=warnings,
        )

    def _closest_sources(self, context: AssembledContext) -> list[SourceCard]:
        limit = self.settings.closest_sources_limit
        if limit <= 0:
            return []
        cards: list[SourceCard] = []
        seen: set[str] = set()
        for passage in context.passages:
            key = passage.chunk_id
            if key in seen:
                continue
            seen.add(key)
            entry = context.citation_map.get(passage.tag)
            if entry is None:
                entry = CitationEntry(
                    tag=passage.tag,
                    chunk_id=passage.chunk_id,
                    doc_id=passage.doc_id,
                    page=passage.page,
                    snippet=make_snippet(passage.text, 160),
                    source_filename=passage.source_filename,
                    heading=passage.heading,
                )
            cards.append(source_card_from_entry(entry))
            if len(cards) >= limit:
                break
        return cards

    def _build_result(
        self,
        *,
        question: str,
        context: AssembledContext,
        raw_answer: str,
        request_id: str,
        started: float,
        model: str,
        fallback_used: bool,
        attempts: int,
        usage: TokenUsage | None,
        prompt_estimate: int,
        warnings: list[str],
    ) -> GenerationResult:
        processed: CitationProcessingResult = process_citations(
            raw_answer,
            context.citation_map,
        )
        latency_ms = max(0.0, (self._clock() - started) * 1000.0)
        result_warnings = list(warnings)
        if processed.invalid_tags:
            result_warnings.append(
                "Removed invalid citation markers: " + ", ".join(processed.invalid_tags)
            )
        if not processed.valid_tags and processed.answer.strip():
            result_warnings.append("Generated answer contained no valid citation markers.")
        if processed.valid_tags and processed.answer.strip() == self.settings.abstain_message:
            result_warnings.append("Answer matched the abstention message.")

        token_usage = usage or self._estimate_usage(
            prompt_estimate=prompt_estimate,
            answer=raw_answer,
        )
        if token_usage.total_tokens == 0:
            token_usage = token_usage.model_copy(
                update={"total_tokens": token_usage.prompt_tokens + token_usage.completion_tokens}
            )

        abstained = processed.answer.strip() == self.settings.abstain_message
        closest = self._closest_sources(context) if abstained else []

        return GenerationResult(
            request_id=request_id,
            question=question,
            answer=processed.answer,
            raw_answer=raw_answer,
            citations=processed.citations,
            closest_sources=closest,
            invalid_citation_tags=processed.invalid_tags,
            abstained=abstained,
            low_confidence=False,
            model=model,
            fallback_used=fallback_used,
            attempts=attempts,
            usage=token_usage,
            latency_ms=latency_ms,
            warnings=result_warnings,
        )

    def _estimate_usage(
        self,
        *,
        prompt_estimate: int,
        answer: str,
    ) -> TokenUsage:
        completion = count_tokens(answer)
        return TokenUsage(
            prompt_tokens=prompt_estimate,
            completion_tokens=completion,
            total_tokens=prompt_estimate + completion,
            estimated=True,
        )

    def _normalize_error(self, exc: Exception) -> GenerationError:
        if isinstance(exc, GenerationError):
            return exc
        if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
            return GenerationTimeoutError(str(exc))
        return GenerationError(str(exc))

    def _is_retryable(self, error: GenerationError) -> bool:
        if isinstance(error, (GenerationTimeoutError, RateLimitError)):
            return True
        if isinstance(error, ProviderError):
            return error.retryable
        return False

    def _backoff_delay(self, attempt: int, error: GenerationError) -> float:
        base: float = float(self.settings.retry_base_delay) * (2**attempt)
        if isinstance(error, RateLimitError) and error.retry_after is not None:
            base = max(base, float(error.retry_after))
        return float(min(base, float(self.settings.retry_max_delay)))

    def _log_failure(
        self,
        request_id: str,
        model: str,
        attempt: int,
        error: Exception,
        *,
        retry_in: float | None,
    ) -> None:
        logger.warning(
            "generation attempt failed request_id=%s model=%s attempt=%s " "retry_in=%s error=%s",
            request_id,
            model,
            attempt,
            retry_in,
            error,
        )

    def _log_result(self, result: GenerationResult) -> None:
        logger.info(
            "generation request completed request_id=%s model=%s fallback_used=%s "
            "attempts=%s abstained=%s prompt_tokens=%s completion_tokens=%s "
            "total_tokens=%s latency_ms=%.2f",
            result.request_id,
            result.model,
            result.fallback_used,
            result.attempts,
            result.abstained,
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
            result.usage.total_tokens,
            result.latency_ms,
            extra={
                "request_id": result.request_id,
                "model_name": result.model,
                "fallback_used": result.fallback_used,
                "attempts": result.attempts,
                "abstained": result.abstained,
                "prompt_tokens": result.usage.prompt_tokens,
                "completion_tokens": result.usage.completion_tokens,
                "total_tokens": result.usage.total_tokens,
                "latency_ms": result.latency_ms,
            },
        )

    def close(self) -> None:
        if self._client is not None and self._owns_client:
            close = getattr(self._client, "close", None)
            if callable(close):
                close()
            self._client = None

    def __enter__(self) -> GenerationService:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
