"""Module 8: grounded answer generation with citations and SSE streaming."""

from hybrid_rag.generation.citations import (
    CitationProcessingResult,
    process_citations,
    source_card_from_entry,
)
from hybrid_rag.generation.client import (
    OpenAICompatibleStreamClient,
    StreamDelta,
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
from hybrid_rag.generation.prompt import (
    ABSTAIN_ANSWER,
    SYSTEM_PROMPT,
    build_context_prompt,
    build_messages,
    escape_context_delimiters,
    select_history,
)
from hybrid_rag.generation.service import GenerationService
from hybrid_rag.generation.sse import format_sse_event

__all__ = [
    "ABSTAIN_ANSWER",
    "SYSTEM_PROMPT",
    "ChatMessage",
    "CitationProcessingResult",
    "DoneEvent",
    "GenerationError",
    "GenerationEvent",
    "GenerationResult",
    "GenerationService",
    "GenerationSettings",
    "GenerationTimeoutError",
    "OpenAICompatibleStreamClient",
    "ProviderError",
    "RateLimitError",
    "SourceCard",
    "StreamDelta",
    "StreamingChatClient",
    "TokenEvent",
    "TokenUsage",
    "build_context_prompt",
    "build_messages",
    "escape_context_delimiters",
    "format_sse_event",
    "load_generation_settings",
    "process_citations",
    "select_history",
    "source_card_from_entry",
]
