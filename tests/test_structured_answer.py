"""Tests for the submission loop and the submission scorers.

`structured_answer` retries a refused `submit_answer` call and never counts a
refused call as the submission; a response with no call gets a reminder and
uses an attempt. `exact_submission` reports NOANSWER when nothing was
submitted. Both decide whether a model's answer counts, so they are pinned
here with a scripted generator and Inspect's real tool execution.
"""

from __future__ import annotations

import asyncio
from typing import cast

import anyio
import pytest
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    ModelName,
    ModelOutput,
)
from inspect_ai.scorer import CORRECT, INCORRECT, NOANSWER, Target
from inspect_ai.solver import Generate, TaskState

from bench.solver.structured_answer import (
    SUBMIT_REMINDER,
    choice_field,
    exact_submission,
    structured_answer,
    submitted_answer,
)

TARGET = Target("good")


def _field(state: TaskState):
    return choice_field("Your answer.", {"good": None})


def _state() -> TaskState:
    return TaskState(
        model=cast(ModelName, "mockllm/model"),
        sample_id=1,
        epoch=1,
        input="What is the answer?",
        messages=[],
        target=TARGET,
    )


def _submit(answer: str) -> ModelOutput:
    return ModelOutput.for_tool_call(
        "mockllm/model", tool_name="submit_answer", tool_arguments={"answer": answer}
    )


def _text(text: str) -> ModelOutput:
    return ModelOutput.from_content("mockllm/model", text)


def _run(outputs: list[ModelOutput], field=_field) -> tuple[TaskState, int]:
    """Run the solver over `outputs`; return the state and the generate count."""
    remaining = list(outputs)
    calls = 0

    async def generate(state: TaskState, tool_calls: str | None = None) -> TaskState:
        nonlocal calls
        calls += 1
        state.output = remaining.pop(0)
        return state

    state = _state()
    solve = structured_answer(field)
    asyncio.run(solve(state, cast(Generate, generate)))

    return state, calls


def test_an_accepted_submission_is_recorded() -> None:
    state, calls = _run([_submit("good")])

    assert calls == 1
    assert submitted_answer(state) == "good"
    assert state.output.completion == "good"


def test_a_refused_submission_is_not_counted_and_is_retried() -> None:
    state, calls = _run([_submit("bad"), _submit("good")])

    assert calls == 2
    assert submitted_answer(state) == "good"
    errors = [m for m in state.messages if isinstance(m, ChatMessageTool) and m.error is not None]
    assert len(errors) == 1, "the refused call should leave an error the model can see"


def test_three_refused_submissions_leave_no_answer() -> None:
    state, calls = _run([_submit("bad"), _submit("bad"), _submit("bad")])

    assert calls == 3
    assert submitted_answer(state) == ""
    assert state.output.completion == ""


def test_a_response_without_a_call_gets_a_reminder() -> None:
    state, calls = _run([_text("let me think"), _submit("good")])

    assert calls == 2
    assert submitted_answer(state) == "good"
    reminders = [
        m
        for m in state.messages
        if isinstance(m, ChatMessageUser) and m.content == SUBMIT_REMINDER
    ]
    assert len(reminders) == 1


def _filtered(text: str) -> ModelOutput:
    return ModelOutput(
        model="mockllm/model",
        choices=[
            ChatCompletionChoice(
                message=ChatMessageAssistant(content=text), stop_reason="content_filter"
            )
        ],
    )


def test_a_content_filter_response_ends_the_attempts() -> None:
    state, calls = _run([_filtered("refused")])

    assert calls == 1
    assert submitted_answer(state) == ""


def test_exact_submission_reports_no_answer_without_a_submission() -> None:
    state = _state()

    score = anyio.run(exact_submission(), state, TARGET)

    assert score.value == NOANSWER


def test_exact_submission_matches_without_normalising() -> None:
    accepted, _ = _run([_submit("good")])
    assert anyio.run(exact_submission(), accepted, TARGET).value == CORRECT

    # "other" is an accepted option, so it reaches exact_submission and is
    # scored as a wrong answer, without case or punctuation normalisation.
    two_options = lambda state: choice_field("Your answer.", {"good": None, "other": None})
    wrong, _ = _run([_submit("other")], field=two_options)
    assert anyio.run(exact_submission(), wrong, TARGET).value == INCORRECT


def test_a_refused_answer_is_never_recorded() -> None:
    # "bad" is refused on every attempt, so nothing is ever recorded.
    state, calls = _run([_submit("bad"), _submit("bad"), _submit("bad")])

    assert calls == 3
    assert submitted_answer(state) == ""
