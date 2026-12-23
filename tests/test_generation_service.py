from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from typing import Any

import pytest

from hybrid_rag.context import AssembledContext, ContextSettings
from hybrid_rag.context.service import ContextAssemblyService
from hybrid_rag.generation import (
    ABSTAIN_ANSWER,
    ChatMessage,
    DoneEvent,
    GenerationError,
    GenerationService,
    GenerationSettings,
    GenerationTimeoutError,
    ProviderError,
    RateLimitError,
    StreamDelta,
    TokenEvent,
    TokenUsage,
)
from hybrid_rag.retrieval import RetrievalCandidate


def make_candidate(index: int) -> RetrievalCandidate:
    return RetrievalCandidate(
        point_id=f"chunk-{index}",
        text=f"passage {index} about hybrid retrieval",
        doc_id=f"doc-{index}",
        doc_title="Manual",
        source=f"/docs/manual-{index}.pdf",
        page_start=index + 1,
        heading_path=["Chapter 1", "Indexing"],
        fused_score=1.0 - index * 0.1,
    )


def make_context(
    count: int = 2,
    *,
    low_confidence: bool = False,
    scores: Sequence[float] | None = None,
) -> AssembledContext:
    service = ContextAssemblyService(ContextSettings(token_budget=5000, use_parent_child=False))
    return service.assemble(
        "What is hybrid retrieval?",
        [make_candidate(index) for index in range(count)],
        scores=scores,
        low_confidence=low_confidence,
    )


class ScriptedClient:
    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessage],
        temperature: float,
        max_tokens: int,
    ) -> Iterator[StreamDelta]:
        self.calls.append(
            {
                "model": model,
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if not self.script:
            raise AssertionError("unexpected LLM call")
        action = self.script.pop(0)
        if isinstance(action, BaseException):
            raise action

        def iterator() -> Iterator[StreamDelta]:
            for item in action:
                if isinstance(item, BaseException):
                    raise item
                yield item

        return iterator()


class FakeClock:
    def __init__(self, *values: float) -> None:
        self.values = iter(values)
        self.last = values[-1] if values else 0.0

    def __call__(self) -> float:
        self.last = next(self.values, self.last)
        return self.last


def parse_sse(frames: list[str]) -> list[tuple[str, Any]]:
    parsed: list[tuple[str, Any]] = []
    for frame in frames:
        lines = [line for line in frame.split("\n") if line]
        event = lines[0].split(": ", 1)[1]
        data = json.loads(lines[1].split(": ", 1)[1])
        parsed.append((event, data))
    return parsed


def test_stream_yields_tokens_and_post_processed_done_result(caplog: Any) -> None:
    context = make_context()
    usage = TokenUsage(prompt_tokens=50, completion_tokens=20, total_tokens=70)
    client = ScriptedClient(
        [
            [
                StreamDelta(text="Hybrid "),
                StreamDelta(text="retrieval [1] works with sparse search [2]."),
                StreamDelta(text=" Ignore invalid [9]."),
                StreamDelta(text="", usage=usage),
            ]
        ]
    )
    sleeps: list[float] = []
    service = GenerationService(
        GenerationSettings(
            primary_model="primary",
            fallback_model="fallback",
            temperature=0.1,
            max_retries=2,
        ),
        client=client,
        sleeper=sleeps.append,
        clock=FakeClock(10.0, 10.25),
    )

    with caplog.at_level(logging.INFO, logger="hybrid_rag.generation"):
        events = list(service.stream("What is hybrid retrieval?", context, request_id="req-1"))

    token_events = [event for event in events if isinstance(event, TokenEvent)]
    assert [event.text for event in token_events] == [
        "Hybrid ",
        "retrieval [1] works with sparse search [2].",
        " Ignore invalid [9].",
    ]
    done = events[-1]
    assert isinstance(done, DoneEvent)
    result = done.result
    assert result.request_id == "req-1"
    assert result.answer == ("Hybrid retrieval [1] works with sparse search [2]. Ignore invalid.")
    assert [card.tag for card in result.citations] == ["[1]", "[2]"]
    assert [card.chunk_id for card in result.citations] == ["chunk-0", "chunk-1"]
    assert result.invalid_citation_tags == ["[9]"]
    assert result.abstained is False
    assert result.low_confidence is False
    assert result.model == "primary"
    assert result.fallback_used is False
    assert result.attempts == 1
    assert result.usage == usage
    assert result.usage.estimated is False
    assert result.latency_ms == 250.0
    assert any("Removed invalid citation markers" in warning for warning in result.warnings)
    assert sleeps == []

    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "primary"
    assert call["temperature"] == 0.1
    assert call["max_tokens"] == 700
    messages = call["messages"]
    assert messages[0].role == "system"
    assert messages[-1].role == "user"
    assert "<context>\n" in messages[-1].content
    assert "What is hybrid retrieval?" in messages[-1].content
    assert "document content" in messages[-1].content.lower()

    assert any("request_id=req-1" in record.message for record in caplog.records)
    assert any("prompt_tokens=50" in record.message for record in caplog.records)
    assert any("total_tokens=70" in record.message for record in caplog.records)
    assert any("latency_ms=250.00" in record.message for record in caplog.records)
    assert caplog.records[-1].__dict__["request_id"] == "req-1"


def test_generate_estimates_usage_and_warns_when_no_valid_citations() -> None:
    client = ScriptedClient([[StreamDelta(text="Answer without markers.")]])
    service = GenerationService(
        GenerationSettings(primary_model="primary", fallback_model=None),
        client=client,
    )
    result = service.generate("question", make_context())

    assert result.answer == "Answer without markers."
    assert result.citations == []
    assert result.usage.estimated is True
    assert result.usage.prompt_tokens > 0
    assert result.usage.completion_tokens > 0
    assert result.usage.total_tokens == (
        result.usage.prompt_tokens + result.usage.completion_tokens
    )
    assert any("no valid citation markers" in warning for warning in result.warnings)
    assert result.fallback_used is False
    assert result.attempts == 1


def test_low_confidence_abstains_without_calling_llm_and_returns_closest_sources() -> None:
    context = make_context(low_confidence=True)
    client = ScriptedClient([])
    service = GenerationService(
        GenerationSettings(
            primary_model="primary",
            fallback_model="fallback",
            closest_sources_limit=1,
        ),
        client=client,
        clock=FakeClock(2.0, 2.02),
    )

    events = list(service.stream("question", context, request_id="abstain-1"))
    assert [type(event) for event in events] == [TokenEvent, DoneEvent]
    assert events[0].text == ABSTAIN_ANSWER
    result = events[-1].result
    assert result.abstained is True
    assert result.answer == ABSTAIN_ANSWER
    assert result.low_confidence is True
    assert result.model is None
    assert result.attempts == 0
    assert [card.chunk_id for card in result.closest_sources] == ["chunk-0"]
    assert result.citations == []
    assert result.usage.total_tokens == 0
    assert result.latency_ms == pytest.approx(20.0)
    assert any("below the threshold" in warning for warning in result.warnings)
    assert client.calls == []


def test_empty_context_abstains_without_closest_sources() -> None:
    client = ScriptedClient([])
    service = GenerationService(GenerationSettings(), client=client)
    result = service.generate("question", AssembledContext(query="question"))
    assert result.abstained is True
    assert result.answer == ABSTAIN_ANSWER
    assert result.closest_sources == []
    assert any("No retrieved chunks" in warning for warning in result.warnings)
    assert client.calls == []


def test_min_relevance_score_filters_passages_and_renumbers_citations() -> None:
    context = make_context(scores=[0.2, 0.9])
    client = ScriptedClient([[StreamDelta(text="The second passage answers this [1].")]])
    service = GenerationService(
        GenerationSettings(
            primary_model="primary",
            fallback_model=None,
            min_relevance_score=0.5,
        ),
        client=client,
    )
    result = service.generate("question", context)

    assert result.answer == "The second passage answers this [1]."
    assert [card.chunk_id for card in result.citations] == ["chunk-1"]
    assert any("1 passage(s) below" in warning for warning in result.warnings)
    user_prompt = client.calls[0]["messages"][-1].content
    assert "passage 1" in user_prompt
    assert "passage 0" not in user_prompt


def test_no_passage_passing_score_threshold_abstains_with_closest_sources() -> None:
    context = make_context(scores=[0.2, 0.9])
    client = ScriptedClient([])
    service = GenerationService(
        GenerationSettings(
            primary_model="primary",
            min_relevance_score=0.95,
            closest_sources_limit=2,
        ),
        client=client,
    )
    result = service.generate("question", context)
    assert result.abstained is True
    assert result.answer == ABSTAIN_ANSWER
    assert result.low_confidence is True
    assert [card.chunk_id for card in result.closest_sources] == ["chunk-0", "chunk-1"]
    assert any("No retrieved chunks passed" in warning for warning in result.warnings)
    assert client.calls == []


def test_retries_timeouts_and_rate_limits_with_backoff() -> None:
    context = make_context()
    client = ScriptedClient(
        [
            GenerationTimeoutError("timeout 1"),
            RateLimitError("rate limited", retry_after=1.5),
            [StreamDelta(text="Recovered [1].")],
        ]
    )
    sleeps: list[float] = []
    service = GenerationService(
        GenerationSettings(
            primary_model="primary",
            fallback_model="fallback",
            max_retries=2,
            retry_base_delay=0.5,
            retry_max_delay=2.0,
        ),
        client=client,
        sleeper=sleeps.append,
    )

    result = service.generate("question", context)

    assert result.answer == "Recovered [1]."
    assert result.model == "primary"
    assert result.fallback_used is False
    assert result.attempts == 3
    assert len(client.calls) == 3
    # First timeout: 0.5 * 2**0; first retry gets rate-limited with Retry-After=1.5
    assert sleeps == [0.5, 1.5]


def test_falls_back_to_secondary_model_after_primary_retries_exhausted() -> None:
    context = make_context()
    client = ScriptedClient(
        [
            GenerationTimeoutError("primary 1"),
            GenerationTimeoutError("primary 2"),
            [StreamDelta(text="Fallback answer [1].")],
        ]
    )
    sleeps: list[float] = []
    service = GenerationService(
        GenerationSettings(
            primary_model="primary",
            fallback_model="fallback",
            max_retries=1,
            retry_base_delay=0.5,
            retry_max_delay=2.0,
        ),
        client=client,
        sleeper=sleeps.append,
    )

    result = service.generate("question", context)

    assert result.answer == "Fallback answer [1]."
    assert result.model == "fallback"
    assert result.fallback_used is True
    assert result.attempts == 3
    assert [call["model"] for call in client.calls] == [
        "primary",
        "primary",
        "fallback",
    ]
    assert sleeps == [0.5]


def test_non_retryable_primary_error_skips_retries_and_uses_fallback() -> None:
    context = make_context()
    client = ScriptedClient(
        [
            ProviderError("bad request", retryable=False, status_code=400),
            [StreamDelta(text="Fallback answer [1].")],
        ]
    )
    sleeps: list[float] = []
    service = GenerationService(
        GenerationSettings(
            primary_model="primary",
            fallback_model="fallback",
            max_retries=3,
            retry_base_delay=0.5,
        ),
        client=client,
        sleeper=sleeps.append,
    )

    result = service.generate("question", context)

    assert result.model == "fallback"
    assert result.fallback_used is True
    assert result.attempts == 2
    assert sleeps == []


def test_all_attempts_fail_raises_and_sse_emits_error_event() -> None:
    context = make_context()
    client = ScriptedClient(
        [
            GenerationTimeoutError("first"),
            GenerationTimeoutError("second"),
        ]
    )
    sleeps: list[float] = []
    service = GenerationService(
        GenerationSettings(
            primary_model="primary",
            fallback_model=None,
            max_retries=1,
            retry_base_delay=0.25,
            retry_max_delay=1.0,
        ),
        client=client,
        sleeper=sleeps.append,
    )
    with pytest.raises(GenerationError, match="All LLM attempts failed"):
        service.generate("question", context)
    assert sleeps == [0.25]

    client.script = [
        GenerationTimeoutError("first"),
        GenerationTimeoutError("second"),
    ]
    frames = list(service.stream_sse("question", context, request_id="err-req"))
    events = parse_sse(frames)
    assert len(events) == 1
    event, data = events[0]
    assert event == "error"
    assert data["request_id"] == "err-req"
    assert "All LLM attempts failed" in data["error"]


def test_stream_sse_emits_token_and_done_frames() -> None:
    context = make_context()
    client = ScriptedClient([[StreamDelta(text="Hello "), StreamDelta(text="world [1].")]])
    service = GenerationService(
        GenerationSettings(primary_model="primary", fallback_model=None),
        client=client,
    )
    frames = list(service.stream_sse("question", context, request_id="sse-1"))
    events = parse_sse(frames)
    assert [event for event, _ in events] == ["token", "token", "done"]
    assert events[0][1] == {"text": "Hello "}
    assert events[1][1] == {"text": "world [1]."}
    done = events[2][1]
    assert done["request_id"] == "sse-1"
    assert done["answer"] == "Hello world [1]."
    assert done["abstained"] is False


def test_sse_abstention_streams_standard_answer_and_closest_sources() -> None:
    context = make_context(low_confidence=True)
    client = ScriptedClient([])
    service = GenerationService(GenerationSettings(), client=client)
    frames = list(service.stream_sse("question", context, request_id="abstain-sse"))
    events = parse_sse(frames)
    assert [event for event, _ in events] == ["token", "done"]
    assert events[0][1] == {"text": ABSTAIN_ANSWER}
    assert events[1][1]["abstained"] is True
    assert events[1][1]["answer"] == ABSTAIN_ANSWER
    assert len(events[1][1]["closest_sources"]) == 2


def test_partial_stream_error_is_not_retried_to_avoid_duplicates() -> None:
    context = make_context()
    client = ScriptedClient(
        [
            [StreamDelta(text="Partial "), GenerationTimeoutError("cut")],
            [StreamDelta(text="should not run")],
        ]
    )
    service = GenerationService(
        GenerationSettings(
            primary_model="primary",
            fallback_model="fallback",
            max_retries=2,
        ),
        client=client,
        sleeper=lambda _: None,
    )
    events: list[Any] = []
    with pytest.raises(GenerationError, match="interrupted"):
        for event in service.stream("question", context):
            events.append(event)
    assert len(events) == 1
    assert events[0].text == "Partial "
    assert len(client.calls) == 1


def test_conversation_history_is_trimmed_and_sent_to_model() -> None:
    context = make_context()
    client = ScriptedClient([[StreamDelta(text="Answer [1].")]])
    service = GenerationService(
        GenerationSettings(
            primary_model="primary",
            fallback_model=None,
            max_history_turns=1,
        ),
        client=client,
    )
    history = [
        ChatMessage(role="user", content="old q"),
        ChatMessage(role="assistant", content="old a"),
        ChatMessage(role="user", content="new q"),
        ChatMessage(role="assistant", content="new a"),
    ]
    service.generate("current question", context, history=history)
    messages = client.calls[0]["messages"]
    assert [message.role for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert [message.content for message in messages[1:3]] == ["new q", "new a"]
    assert "current question" in messages[-1].content


def test_missing_base_url_raises_generation_error() -> None:
    service = GenerationService(
        GenerationSettings(llm_base_url=None, primary_model="primary"),
    )
    with pytest.raises(GenerationError, match="llm_base_url"):
        service.generate("question", make_context())
