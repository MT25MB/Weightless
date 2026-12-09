"""Truncation recovery: unclosed think blocks and answer-budget boundaries."""

from __future__ import annotations

from pathlib import Path

from scripts.filter_data import RowValidator
from scripts.generate_data import strip_think_tags
from weightless.task_schema import load_task_config

LT = chr(60)
GT = chr(62)
OPEN = LT + "think" + GT
CLOSE = LT + "/think" + GT
TASKS_DIR = Path(__file__).resolve().parents[1] / "configs" / "tasks"


def gate(task: str, response: str) -> str | None:
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    return RowValidator(config, dedupe=False).validate(
        {
            "task_id": config.task_id,
            "teacher_model": "t",
            "prompt": "p",
            "response": response,
        }
    )


def test_a_truncated_think_block_is_dropped_entirely():
    truncated = "find . -type f " + OPEN + "The user wants me to"

    assert strip_think_tags(truncated) == "find . -type f"


def test_a_truncated_think_block_with_no_answer_becomes_empty():
    truncated = OPEN + "reasoning that never finished"

    assert strip_think_tags(truncated) == ""
    assert gate("cli_helper", "") == "empty_response"


def test_a_closed_think_block_keeps_the_answer_after_it():
    text = OPEN + "plan" + CLOSE + "mkdir -p build"

    assert strip_think_tags(text) == "mkdir -p build"
    assert gate("cli_helper", strip_think_tags(text)) is None


def test_an_answer_at_the_char_budget_passes_but_one_over_fails():
    budget = load_task_config(TASKS_DIR / "cli_helper.yaml").validation.max_chars
    at_budget = "find " + "." * (budget - 5)
    over_budget = at_budget + "x"

    assert len(at_budget) == budget
    assert gate("cli_helper", at_budget) is None
    assert gate("cli_helper", over_budget) == "too_long"


def test_truncated_json_is_reported_as_invalid_json():
    truncated = '{"event": "login", "user": "alice"'

    assert gate("json_formatter", truncated) == "invalid_json"


def test_truncated_regex_is_reported_as_invalid_regex():
    truncated = r"^[a-z0-9._%+-]+@[a-z"

    assert gate("regex_builder", truncated) == "invalid_regex"
