"""Repeated runs over identical inputs must produce identical gate results."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import eval_model as em
from scripts import filter_data as fd
from scripts import smoke_check as sc
from weightless.task_schema import load_task_config

TASKS_DIR = Path(__file__).resolve().parents[1] / "configs" / "tasks"


@pytest.mark.parametrize(
    "config_name", ("cli_helper.yaml", "json_formatter.yaml", "regex_builder.yaml")
)
def test_filtering_twice_is_identical(config_name):
    config = load_task_config(TASKS_DIR / config_name)
    task = config_name.removesuffix(".yaml")
    rows = [
        {
            "prompt": "first request",
            "response": sc.GOOD_RESPONSES[task],
            "task_id": config.task_id,
            "teacher_model": "t",
        },
        # A repeated prompt exercises the stateful dedupe path.
        {
            "prompt": "first request",
            "response": sc.GOOD_RESPONSES[task],
            "task_id": config.task_id,
            "teacher_model": "t",
        },
        {
            "prompt": "second request",
            "response": sc.BAD_RESPONSES[task][0],
            "task_id": config.task_id,
            "teacher_model": "t",
        },
    ]

    def run():
        validator = fd.RowValidator(config)
        return [(validator.validate(row), row["prompt"]) for row in rows]

    assert run() == run()


def test_evaluation_twice_is_identical():
    config = load_task_config()
    rows = [
        {
            "prompt": "list files",
            "response": "find . -type f",
            "task_id": config.task_id,
            "teacher_model": "t",
        }
    ]
    predict = lambda prompt: "find . -type f"

    def run():
        result = em.evaluate_rows(rows, config, predict, predict, "base", "student")
        return (
            result.baseline.to_dict(),
            result.student.to_dict(),
            result.per_example,
        )

    assert run() == run()


def test_smoke_check_is_stable_across_runs():
    assert sc.run_smoke() == sc.run_smoke()
