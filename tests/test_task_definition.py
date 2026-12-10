"""Data-integrity tests for the chess-puzzles task itself.

Every published puzzle must have a valid FEN and a target that is a legal move
in that position; a bad row would make the benchmark unanswerable. These run
offline against the checked-in CSV.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import chess
import pytest

from bench.task.chess_puzzles import PUZZLES_FILENAME, QUESTION_TEMPLATE, VERSION, chess_puzzles

with Path(PUZZLES_FILENAME).open(encoding="utf-8") as puzzles:
    CSV_ROWS = sum(1 for _ in csv.DictReader(puzzles))


def _task(epochs: int = 1):
    return chess_puzzles(
        epochs=epochs, max_output_tokens=1_000, compaction_threshold_tokens=500
    )


def test_the_dataset_matches_the_csv() -> None:
    assert len(_task().dataset) == CSV_ROWS


def test_every_puzzle_has_a_legal_target() -> None:
    illegal = []
    for sample in _task().dataset:
        board = chess.Board(str(sample.input))
        move = chess.Move.from_uci(str(sample.target))
        if not board.is_legal(move):
            illegal.append((sample.id, sample.input, sample.target))

    assert illegal == []


def test_every_fen_is_valid() -> None:
    for sample in _task().dataset:
        board = chess.Board(str(sample.input))
        assert board.is_valid(), sample.id


def test_epochs_are_passed_through() -> None:
    assert _task(epochs=3).epochs == 3


def test_the_question_template_names_the_fen() -> None:
    fen = "6k1/8/8/8/8/8/8/6K1 w - - 0 1"

    assert fen in QUESTION_TEMPLATE.format(prompt=fen)


def test_the_version_is_a_semantic_version() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", VERSION), VERSION
