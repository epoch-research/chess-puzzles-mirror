"""Settings for a final call that asks a model to answer now, without further reasoning.

The model is given as a task sees it (`state.model`) and looked up by its own name, without the
provider in front: the same Epoch model is `epoch/<name>` on Hawk and `owl/<name>` in an owl run.
"""

from inspect_ai.model import ModelName
from inspect_ai.tool import ToolChoice, ToolFunction

from bench.model.epoch.config import try_parse_epoch_model
from bench.reasoning import REASONING_EFFORTS, ReasoningEffort


def lowest_reasoning_effort(model: ModelName) -> ReasoningEffort | None:
    """`none` when the model supports it, otherwise its lowest reasoning effort.

    `None` when the model declares no reasoning efforts or isn't an Epoch model.
    """
    epoch_model = try_parse_epoch_model(model.name)
    if epoch_model is None or not epoch_model.config.thinking_settings:
        return None
    settings = epoch_model.config.thinking_settings
    return next(effort for effort in REASONING_EFFORTS if effort in settings)


def supports_forced_tool_choice(model: ModelName) -> bool:
    """Whether a tool can be forced via `tool_choice`.

    Non-Epoch models are assumed to support it; only an Epoch model that opts out via models.yaml
    (`supports_tool_choice: false`) doesn't.
    """
    epoch_model = try_parse_epoch_model(model.name)
    return epoch_model is None or epoch_model.supports_tool_choice


def forced_tool_choice(model: ModelName, tool_name: str) -> ToolChoice:
    """Returns `ToolFunction(tool_name)` if the model supports forced tool choice, else "auto"."""
    return ToolFunction(tool_name) if supports_forced_tool_choice(model) else "auto"
