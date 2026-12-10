"""Offline tests for the task schema validator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import validate_task_schemas as vts
from weightless.task_schema import load_task_config

TASKS_DIR = Path(__file__).resolve().parents[1] / "configs" / "tasks"


def write_config(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


BASE_YAML = (
    "task_id: {task_id}\n"
    "name: Custom task\n"
    "description: A custom task.\n"
    "teacher_prompt_template: 'Output one line for: {{prompt}}'\n"
    "seed_prompts:\n  - do it\n"
    "validation:\n"
    "  single_line: true\n"
    "  max_chars: 200\n"
    "  forbid_backticks: true\n"
    "  allowed_first_tokens: [find]\n"
)


def test_the_real_configs_validate_cleanly():
    configs, problems = vts.load_configs(TASKS_DIR, list(vts.TASKS))
    summary = vts.validate(configs)

    assert problems == []
    assert summary["ok"] is True
    assert all(row["boundary"]["ok"] for row in summary["tasks"])


def test_boundary_fixtures_hit_the_edges(tmp_path):
    config = load_task_config(TASKS_DIR / "cli_helper.yaml")
    answer = vts.boundary_answer("cli_helper", config)

    assert len(answer) == config.validation.max_chars
    assert vts.boundary_check("cli_helper", config)["at_budget"] == "pass"


def test_an_unreadable_config_is_a_problem(tmp_path):
    write_config(tmp_path / "cli_helper.yaml", BASE_YAML.format(task_id="cli_helper_v1") + "unknown_field: 1\n")

    configs, problems = vts.load_configs(tmp_path, ["cli_helper"])

    assert configs == {}
    assert problems and "unknown_field" in problems[0]


def test_duplicate_task_ids_are_detected(tmp_path):
    write_config(tmp_path / "a.yaml", BASE_YAML.format(task_id="same_v1"))
    configs, _ = vts.load_configs(tmp_path, ["a"])
    configs["b"] = configs["a"]

    summary = vts.validate(configs)

    assert summary["ok"] is False
    assert any("duplicate task_id" in problem for problem in summary["problems"])


def test_mock_mode_validates_in_memory_fixtures(tmp_path, capsys):
    code = vts.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    payload = json.loads((tmp_path / vts.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert len(payload["tasks"]) == len(vts.TASKS)


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = vts.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written_for_real_configs(tmp_path):
    output = tmp_path / "out"

    assert vts.main(["--output-dir", str(output)]) == 0

    payload = json.loads((output / vts.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is False
    assert {row["task"] for row in payload["tasks"]} == set(vts.TASKS)


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        vts.main(["--tasks", "nope"])
