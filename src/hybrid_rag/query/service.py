"""End-to-end Module 4 query processing service."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hybrid_rag.query.config import QuerySettings, load_query_settings
from hybrid_rag.query.errors import QueryProcessingError
from hybrid_rag.query.expansion import generate_hyde_passage, generate_paraphrases
from hybrid_rag.query.filters import extract_filters, merge_filters, parse_filters
from hybrid_rag.query.heuristics import analyze_query
from hybrid_rag.query.llm import ChatClient, OpenAICompatibleChatClient
from hybrid_rag.query.models import (
    ChatMessage,
    ProcessedQuery,
    QueryFilters,
    QueryVariant,
    VariantKind,
)
from hybrid_rag.query.normalize import detect_language, normalize_query
from hybrid_rag.query.rewrite import LLMQueryRewriter, NullQueryRewriter, QueryRewriter


class QueryProcessor:
    """Turn a user question into effective retrieval inputs.

    The processor normalizes the query, optionally rewrites follow-ups with a
    lightweight LLM, extracts payload filters, computes dense/sparse weights
    and optionally generates multi-query paraphrases or a HyDE passage.
    """

    def __init__(
        self,
        settings: QuerySettings | None = None,
        *,
        config_path: str | Path | None = None,
        llm_client: ChatClient | None = None,
        rewriter: QueryRewriter | None = None,
    ) -> None:
        self.settings = settings or load_query_settings(config_path)
        self.llm: ChatClient | None
        self._owns_llm = False
        if llm_client is not None:
            self.llm = llm_client
        elif self.settings.llm_base_url:
            self.llm = OpenAICompatibleChatClient(
                base_url=self.settings.llm_base_url,
                api_key=self.settings.llm_api_key,
                model=self.settings.llm_model,
                timeout_seconds=self.settings.llm_timeout_seconds,
            )
            self._owns_llm = True
        else:
            self.llm = None

        self.rewriter: QueryRewriter
        self._rewrite_available: bool
        if rewriter is not None:
            self.rewriter = rewriter
            self._rewrite_available = True
        elif self.settings.rewrite_enabled and self.llm is not None:
            self.rewriter = LLMQueryRewriter(
                self.llm,
                max_history_messages=self.settings.max_history_messages,
                max_tokens=self.settings.rewrite_max_tokens,
                temperature=self.settings.llm_temperature,
            )
            self._rewrite_available = True
        else:
            self.rewriter = NullQueryRewriter()
            self._rewrite_available = False

    def process(
        self,
        query: str,
        *,
        history: Sequence[ChatMessage | Mapping[str, Any]] = (),
        filters: QueryFilters | Mapping[str, Any] | None = None,
    ) -> ProcessedQuery:
        """Process one user question into a :class:`ProcessedQuery`."""

        normalized = normalize_query(query, max_chars=self.settings.max_query_chars)
        if not normalized:
            raise QueryProcessingError("Query must not be empty.")
        messages = self._coerce_history(history)
        warnings: list[str] = []

        language = (
            detect_language(normalized, fallback=self.settings.default_language)
            if self.settings.language_detection_enabled
            else self.settings.default_language
        )

        extraction = extract_filters(normalized, infer=self.settings.infer_filters)
        working_query = extraction.query or normalized
        extracted_filters: list[QueryFilters] = [extraction.filters]

        standalone = working_query
        if messages and self.settings.rewrite_enabled:
            if not self._rewrite_available:
                warnings.append(
                    "Conversation history ignored: no LLM configured for query rewriting."
                )
            else:
                try:
                    rewritten = normalize_query(
                        self.rewriter.rewrite(working_query, messages),
                        max_chars=self.settings.max_query_chars,
                    )
                    if rewritten:
                        standalone = rewritten
                    else:
                        warnings.append(
                            "Query rewrite returned an empty query; using original text."
                        )
                except Exception as exc:
                    warnings.append(f"Query rewrite failed; using original text: {exc}")

        if standalone != working_query:
            rewrite_extraction = extract_filters(
                standalone,
                infer=self.settings.infer_filters,
            )
            standalone = rewrite_extraction.query or standalone
            extracted_filters.append(rewrite_extraction.filters)

        combined_filters = merge_filters(*extracted_filters, parse_filters(filters))
        analysis = analyze_query(
            standalone,
            long_query_words=self.settings.long_query_words,
        )
        variants = self._expand(standalone, warnings)

        return ProcessedQuery(
            original_query=normalized,
            standalone_query=standalone,
            dense_query_text=standalone,
            sparse_query_text=standalone,
            language=language,
            query_type=analysis.query_type,
            dense_weight=analysis.dense_weight,
            sparse_weight=analysis.sparse_weight,
            filters=combined_filters,
            variants=variants,
            warnings=warnings,
        )

    def _expand(self, query: str, warnings: list[str]) -> list[QueryVariant]:
        mode = self.settings.expansion_mode
        if mode == "off":
            return []
        if self.llm is None:
            warnings.append(f"Query expansion ({mode}) skipped: no LLM configured.")
            return []
        try:
            if mode == "multi_query":
                paraphrases = generate_paraphrases(
                    query,
                    self.llm,
                    count=self.settings.num_paraphrases,
                    max_tokens=self.settings.expansion_max_tokens,
                    temperature=self.settings.expansion_temperature,
                )
                if not paraphrases:
                    warnings.append("Multi-query expansion returned no paraphrases.")
                return [
                    QueryVariant(
                        kind=VariantKind.PARAPHRASE,
                        query=item,
                        dense_query_text=item,
                        sparse_query_text=item,
                    )
                    for item in paraphrases
                ]
            passage = generate_hyde_passage(
                query,
                self.llm,
                max_tokens=self.settings.expansion_max_tokens,
                temperature=self.settings.expansion_temperature,
            )
            return [
                QueryVariant(
                    kind=VariantKind.HYDE,
                    query=passage,
                    dense_query_text=passage,
                    sparse_query_text=None,
                )
            ]
        except Exception as exc:
            warnings.append(f"Query expansion ({mode}) failed: {exc}")
            return []

    @staticmethod
    def _coerce_history(
        history: Sequence[ChatMessage | Mapping[str, Any]],
    ) -> list[ChatMessage]:
        messages: list[ChatMessage] = []
        for item in history:
            if isinstance(item, ChatMessage):
                messages.append(item)
            else:
                messages.append(ChatMessage.model_validate(item))
        return messages

    def close(self) -> None:
        if self._owns_llm and self.llm is not None:
            close = getattr(self.llm, "close", None)
            if callable(close):
                close()

    def __enter__(self) -> QueryProcessor:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
