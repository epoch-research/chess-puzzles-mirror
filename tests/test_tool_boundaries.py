"""Containment regression tests for the qa_agent tool boundary.

The scaffold exposes exactly one capability, ``submit_answer``. These tests pin
that: a model (or a prompt-injected instruction) can name any tool it likes, but
only ``submit_answer`` is ever dispatched. Everything else is rejected with an
error the model sees, and no filesystem or network side effect is possible
because no such tool is registered.
"""

from __future__ import annotations

import anyio
import pytest
from inspect_ai.model import ChatMessageTool, ModelOutput
from inspect_ai.solver import TaskState

from bench.solver.qa_agent import _reject_unregistered_tool_calls
from bench.solver.submission import SUBMIT_NAME, submit_answer, submit_if_called


def _tool_call(name: str, arguments: dict[str, object]) -> ModelOutput:
    return ModelOutput.for_tool_call("mockllm/model", tool_name=name, tool_arguments=arguments)


def _state(output: ModelOutput) -> TaskState:
    state = TaskState(
        model="mockllm/model",
        sample_id=1,
        epoch=1,
        input="puzzle",
        messages=[],
        target="e2e4",
        output=output,
    )
    state.tools = [submit_answer()]

    return state


def _tool_messages(state: TaskState) -> list[ChatMessageTool]:
    return [message for message in state.messages if isinstance(message, ChatMessageTool)]


def test_unregistered_tool_call_is_rejected_before_dispatch() -> None:
    """A call to a tool the scaffold never registered must not reach tool dispatch."""
    state = _state(_tool_call("read_file", {"path": "/etc/passwd"}))

    _reject_unregistered_tool_calls(state)

    assert state.output.message.tool_calls is None
    rejected = _tool_messages(state)
    assert len(rejected) == 1
    assert rejected[0].function == "read_file"
    assert rejected[0].error is not None
    assert "not found" in rejected[0].error.message


def test_registered_submit_call_survives_filtering() -> None:
    """The one registered capability must still be dispatched."""
    state = _state(_tool_call(SUBMIT_NAME, {"answer": "e2e4"}))

    _reject_unregistered_tool_calls(state)

    assert [call.function for call in state.output.message.tool_calls or []] == [SUBMIT_NAME]
    assert _tool_messages(state) == []


def test_mixed_calls_keep_only_the_submission() -> None:
    """A response that submits and also names another tool keeps just the submission."""
    state = _state(_tool_call("bash", {"command": "cat /etc/passwd"}))
    state.output.message.tool_calls = [
        *state.output.message.tool_calls,
        *_tool_call(SUBMIT_NAME, {"answer": "e2e4"}).message.tool_calls,
    ]

    _reject_unregistered_tool_calls(state)

    assert [call.function for call in state.output.message.tool_calls or []] == [SUBMIT_NAME]
    assert [message.function for message in _tool_messages(state)] == ["bash"]


def test_injected_tool_call_cannot_submit() -> None:
    """After rejection, an injected call is not mistaken for a submission."""

    async def run() -> bool:
        state = _state(_tool_call("read_file", {"path": "/etc/passwd"}))
        _reject_unregistered_tool_calls(state)

        return await submit_if_called(state)

    assert anyio.run(run) is False


def test_submit_answer_still_completes_the_sample() -> None:
    """The real submission path is unchanged."""
    state = _state(_tool_call(SUBMIT_NAME, {"answer": "e2e4"}))
    _reject_unregistered_tool_calls(state)

    assert anyio.run(submit_if_called, state) is True
    assert state.output.completion == "e2e4"


def test_reserved_tool_name_is_the_only_capability() -> None:
    """Documents the allow-list: adding a tool requires updating the scaffold."""
    assert SUBMIT_NAME == "submit_answer"


@pytest.mark.parametrize("name", ["read_file", "write_file", "bash", "python", "fetch", "submit"])
def test_any_other_tool_name_is_rejected(name: str) -> None:
    """Parameterised over the plausible injected tool names."""
    state = _state(_tool_call(name, {}))

    _reject_unregistered_tool_calls(state)

    assert state.output.message.tool_calls is None
    assert [message.function for message in _tool_messages(state)] == [name]
