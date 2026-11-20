from pathlib import Path

import chess
from inspect_ai import Task, task, Epochs
from inspect_ai.dataset import csv_dataset
from inspect_ai.solver import TaskState, prompt_template

from bench.solver.qa_agent import qa_agent
from bench.solver.structured_answer import exact_submission, single_choice_answer
from bench.task.chess_puzzles.scorer import chess_move

PUZZLES_FILENAME = str(Path(__file__).parent / "puzzles.csv")
VERSION = "2.1.0"
# Output tokens across all of a sample's model turns (qa_agent), for every model.
OUTPUT_TOKEN_BUDGET = 1_000_000

QUESTION_TEMPLATE = (
    "Below is a FEN string representing the state of a chess game. Analyze the position and "
    "determine the best next move for the player whose turn it is.\n"
    "\n"
    "{prompt}"
)


SUBMIT_DESCRIPTION = (
    "Submit the best next move as a four-character string stating the starting and ending squares "
    "of the piece to be moved, e.g. b1c3. The conversation will end immediately."
)


FINAL_ANSWER_PROMPT = (
    "You have run out of output tokens. Do not reason any further: call `submit_answer` now with "
    "your best move."
)


@task(name="Chess Puzzles")
def chess_puzzles(
    *,
    epochs: int = 1,
    max_output_tokens: int = OUTPUT_TOKEN_BUDGET,
    compaction_threshold_tokens: int | None = None,
) -> Task:
    """Single-move chess puzzles, answered through qa_agent.

    Without `compaction_threshold_tokens`, qa_agent computes it from the model's context window.

    2.0.0 replaced the one-call harness (where a response cut off at the model's output token limit
    scored as no answer) with qa_agent, which continues cut-off responses and forces a final answer
    if the token budget runs out.
    """
    dataset = csv_dataset(PUZZLES_FILENAME, auto_id=True)

    plan = [
        prompt_template(QUESTION_TEMPLATE),
        qa_agent(
            max_output_tokens=max_output_tokens,
            compaction_threshold_tokens=compaction_threshold_tokens,
            submit_description=SUBMIT_DESCRIPTION,
            final_answer_prompt=FINAL_ANSWER_PROMPT,
        ),
    ]

    reducers = ["mean"]

    return Task(
        dataset=dataset,
        plan=plan,
        scorer=chess_move(),
        epochs=Epochs(epochs, reducers),
        metadata={
            "epochai-benchmark-version": VERSION,
            # Internally, logs are public only if the task is also in our logs allowlist
            "inspect-log-public": True,
        },
    )


def _legal_moves(state: TaskState) -> list[str]:
    return [move.uci() for move in chess.Board(state.input_text).legal_moves]


@task(name="Chess Puzzles (Decision)")
def chess_puzzles_decision(*, epochs: int = 1, shuffle: bool = False) -> Task:
    return Task(
        dataset=csv_dataset(PUZZLES_FILENAME, auto_id=True),
        solver=[
            prompt_template(QUESTION_TEMPLATE),
            single_choice_answer(_legal_moves, shuffle=shuffle, description=SUBMIT_DESCRIPTION),
        ],
        scorer=exact_submission(),
        epochs=Epochs(epochs, ["mean"]),
        metadata={
            "epochai-benchmark-version": VERSION,
            # Internally, logs are public only if the task is also in our logs allowlist
            "inspect-log-public": True,
        },
    )
