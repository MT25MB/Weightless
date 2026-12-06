"""Offline tests for training-plan construction and backend injection."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import train_student as ts
from weightless.task_schema import load_task_config


def write_split(path: Path, prompts: list[str]) -> None:
    rows = [
        {
            "prompt": prompt,
            "response": "find . -maxdepth 1 -type f",
            "task_id": "cli_helper_v1",
            "teacher_model": "local-teacher",
        }
        for prompt in prompts
    ]
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )


def test_dry_run_validates_splits_and_writes_nothing(tmp_path, capsys):
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    write_split(train_path, ["prompt one", "prompt two"])
    write_split(val_path, ["prompt three"])
    output_dir = tmp_path / "student"

    code = ts.main(
        [
            "--train-data", str(train_path),
            "--val-data", str(val_path),
            "--output-dir", str(output_dir),
            "--base-model", "local-base",
            "--epochs", "3",
            "--seed", "7",
            "--dry-run",
        ]
    )
    printed = capsys.readouterr().out

    assert code == 0
    assert "[dry-run] no model files written" in printed
    plan = json.loads(printed[printed.index("{"):])
    assert plan["train_rows"] == 2
    assert plan["val_rows"] == 1
    assert plan["epochs"] == 3
    assert plan["seed"] == 7
    assert not output_dir.exists()


def test_duplicate_prompt_across_splits_is_reported(tmp_path):
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    write_split(train_path, ["shared prompt"])
    write_split(val_path, ["SHARED  PROMPT"])
    validator = ts.RowValidator(load_task_config())

    train_rows, val_rows, problems = ts.load_splits(train_path, val_path, validator)

    assert len(train_rows) == 1
    assert val_rows == []
    assert any("duplicate_prompt_normalized" in problem for problem in problems)


def test_run_training_uses_injected_backend(tmp_path):
    plan = ts.TrainingPlan("base", tmp_path / "out", 1, 42, 2, 1, "cli_helper_v1")
    calls = []
    backend = lambda p, tr, va: calls.append((p, len(tr), len(va)))  # noqa: E731

    ts.run_training(plan, [{"prompt": "a"}], [{"prompt": "b"}], backend)

    assert calls == [(plan, 1, 1)]


def test_run_training_rejects_empty_splits(tmp_path):
    plan = ts.TrainingPlan("base", tmp_path / "out", 1, 42, 0, 0, "cli_helper_v1")
    try:
        ts.run_training(plan, [], [], lambda *_: None)
    except ValueError:
        pass
    else:
        raise AssertionError("empty splits should be rejected")
