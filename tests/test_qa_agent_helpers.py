"""Unit tests for qa_agent's response handling, without a model.

These pin the two decisions that keep a submission honest: a response cut off
at the output cap keeps no truncated tool call, and encrypted reasoning too
large to replay is replaced by its summary (or refused when there is none).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    CompactionNative,
    CompactionSummary,
    ContentReasoning,
    ContentText,
    ModelOutput,
)
from inspect_ai.tool import ToolCall

from bench.solver.qa_agent import (
    MAX_REPLAYED_ENCRYPTED_REASONING_CHARS,
    REASONING_SUMMARY_HEADER,
    _drop_cut_off_tool_calls,
    _pick_compaction_strategy,
    _summarize_oversized_reasoning,
)


def _output(stop_reason: str, *, call: bool = True) -> ModelOutput:
    calls = (
        [ToolCall(id="c1", function="submit_answer", arguments={"answer": "b2b3"})]
        if call
        else None
    )
    message = ChatMessageAssistant(content=[], tool_calls=calls)
    return ModelOutput(
        model="mockllm/model",
        choices=[ChatCompletionChoice(message=message, stop_reason=stop_reason)],
    )


def _reasoning(length: int, *, summary: str | None) -> ContentReasoning:
    return ContentReasoning(reasoning="x" * length, redacted=True, summary=summary)


def _message(content: list) -> ChatMessageAssistant:
    return ChatMessageAssistant(content=content)


def test_a_cut_off_response_drops_its_tool_calls() -> None:
    output = _output("max_tokens")

    _drop_cut_off_tool_calls(output)

    assert output.message.tool_calls is None


def test_a_completed_response_keeps_its_tool_calls() -> None:
    output = _output("tool_calls")

    _drop_cut_off_tool_calls(output)

    assert output.message.tool_calls is not None
    assert len(output.message.tool_calls) == 1


def test_oversized_reasoning_is_replaced_by_its_summary() -> None:
    message = _message(
        [_reasoning(MAX_REPLAYED_ENCRYPTED_REASONING_CHARS + 1, summary="the gist")]
    )

    assert _summarize_oversized_reasoning(message) == 1
    replacement = message.content[0]
    assert isinstance(replacement, ContentText)
    assert REASONING_SUMMARY_HEADER in replacement.text
    assert "the gist" in replacement.text


def test_oversized_reasoning_without_a_summary_is_refused() -> None:
    message = _message([_reasoning(MAX_REPLAYED_ENCRYPTED_REASONING_CHARS + 1, summary=None)])

    with pytest.raises(ValueError, match="no summary"):
        _summarize_oversized_reasoning(message)


def test_small_reasoning_is_kept() -> None:
    message = _message([_reasoning(10, summary="s")])

    assert _summarize_oversized_reasoning(message) == 0
    assert isinstance(message.content[0], ContentReasoning)


def _model(api_class: str) -> SimpleNamespace:
    return SimpleNamespace(api=type(api_class, (), {})())


def test_openai_and_its_epoch_wrapper_get_native_compaction() -> None:
    for api in ("OpenAIAPI", "EpochOpenAIAPI"):
        assert isinstance(_pick_compaction_strategy(_model(api), 1_000), CompactionNative)


def test_other_providers_get_summary_compaction() -> None:
    assert isinstance(
        _pick_compaction_strategy(_model("AnthropicAPI"), 1_000), CompactionSummary
    )


def test_the_epochxai_wrapper_is_not_treated_as_openai() -> None:
    # EpochxAIAPI subclasses EpochOpenAIAPI, so the exact class-name check is
    # what keeps it on summary compaction.
    assert isinstance(_pick_compaction_strategy(_model("EpochxAIAPI"), 1_000), CompactionSummary)
