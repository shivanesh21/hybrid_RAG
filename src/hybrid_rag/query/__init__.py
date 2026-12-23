"""Module 4: query normalization, rewriting, expansion and filter extraction."""

from hybrid_rag.query.config import QuerySettings, load_query_settings
from hybrid_rag.query.errors import QueryProcessingError
from hybrid_rag.query.expansion import generate_hyde_passage, generate_paraphrases
from hybrid_rag.query.filters import (
    FilterExtraction,
    extract_filters,
    merge_filters,
    parse_filters,
)
from hybrid_rag.query.fusion import FusedResult, reciprocal_rank_fusion
from hybrid_rag.query.heuristics import analyze_query
from hybrid_rag.query.llm import ChatClient, OpenAICompatibleChatClient
from hybrid_rag.query.models import (
    ChatMessage,
    ProcessedQuery,
    QueryAnalysis,
    QueryFilters,
    QueryType,
    QueryVariant,
    VariantKind,
)
from hybrid_rag.query.normalize import detect_language, normalize_query
from hybrid_rag.query.rewrite import LLMQueryRewriter, NullQueryRewriter, QueryRewriter
from hybrid_rag.query.service import QueryProcessor

__all__ = [
    "ChatClient",
    "ChatMessage",
    "FilterExtraction",
    "FusedResult",
    "LLMQueryRewriter",
    "NullQueryRewriter",
    "OpenAICompatibleChatClient",
    "ProcessedQuery",
    "QueryAnalysis",
    "QueryFilters",
    "QueryProcessingError",
    "QueryProcessor",
    "QueryRewriter",
    "QuerySettings",
    "QueryType",
    "QueryVariant",
    "VariantKind",
    "analyze_query",
    "detect_language",
    "extract_filters",
    "generate_hyde_passage",
    "generate_paraphrases",
    "load_query_settings",
    "merge_filters",
    "normalize_query",
    "parse_filters",
    "reciprocal_rank_fusion",
]
