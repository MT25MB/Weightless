"""Offline tests for the deterministic prompt fuzzer."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import fuzz_prompts as fz
from scripts.filter_data import RowValidator
from weightless.task_schema import load_task_config

TASKS_DIR = Path(__file__).resolve().parents[1] / "configs" / "tasks"


def test_identity_case_is_accepted_for_every_task():
    for task in fz.TASKS:
        rows = fz.build_cases(task)
        identity = next(row for row in rows if row["mutation"] == "identity")

        assert identity["expected"] == "accept"
        assert identity["gate_reason"] is None


def test_labels_are_ground_truth_from_the_gatekeeper():
    for task in fz.TASKS:
        config = load_task_config(TASKS_DIR / f"{task}.yaml")
        validator = RowValidator(config, dedupe=False)
        for row in fz.build_cases(task):
            reason = validator.validate(row)

            assert row["expected"] == ("reject" if reason is not None else "accept")
            assert row["gate_reason"] == reason


def test_generation_is_deterministic_per_seed():
    first = fz.build_cases("cli_helper", seed=7)
    second = fz.build_cases("cli_helper", seed=7)
    other = fz.build_cases("cli_helper", seed=8)

    assert first == second
    assert {row["mutation"] for row in first} == {row["mutation"] for row in other}


def test_count_limits_the_mutations():
    rows = fz.build_cases("json_formatter", count=3)

    assert len(rows) == 3
    assert len({row["mutation"] for row in rows}) == 3


def test_dry_run_writes_nothing(tmp_path, capsys):
    out = tmp_path / "fuzz"

    assert fz.main(["--task", "cli_helper", "--out-dir", str(out), "--dry-run"]) == 0

    assert not out.exists()
    assert "[dry-run]" in capsys.readouterr().out


def test_cases_are_written_as_jsonl(tmp_path):
    out = tmp_path / "fuzz"

    assert fz.main(["--task", "regex_builder", "--out-dir", str(out)]) == 0

    rows = [
        json.loads(line)
        for line in (out / "regex_builder.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert len(rows) == summary["regex_builder"]["rows"]
    assert any(row["expected"] == "reject" for row in rows)
