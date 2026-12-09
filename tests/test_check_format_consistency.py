"""Offline tests for the format consistency auditor."""

from __future__ import annotations

import json

from scripts import check_format_consistency as cfc
from weightless.task_schema import load_task_config

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)
TASKS_DIR = cfc.TASKS_DIR


def rules(task: str):
    return load_task_config(TASKS_DIR / f"{task}.yaml").validation


def anomalies(task: str, raw: str) -> list[str]:
    return cfc.inspect_row(raw, task, rules(task))["anomalies"]


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_clean_answers_are_consistent():
    assert anomalies("cli_helper", "mkdir -p build") == []
    assert anomalies(
        "json_formatter",
        '{"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t"}',
    ) == []
    assert anomalies("regex_builder", r"^\d{4}$") == []


def test_markdown_fences_are_reported():
    assert "markdown_fence" in anomalies("cli_helper", "```bash\nmkdir -p build\n```")
    assert "markdown_fence" in anomalies(
        "json_formatter",
        '```json\n{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}\n```',
    )


def test_prose_leakage_is_reported_per_task():
    assert "leading_prose" in anomalies("cli_helper", "Here is the command: find . -type f")
    assert anomalies("json_formatter", 'Here you go: {"event": "x"} done') and {
        "leading_prose",
        "trailing_prose",
    } <= set(anomalies("json_formatter", 'Here you go: {"event": "x"} done'))
    assert "leading_prose" in anomalies("regex_builder", "Here is the regex: ^a$")
    assert "trailing_prose" in anomalies("cli_helper", "find . -type f.")


def test_think_residue_is_reported():
    result = cfc.inspect_row("find . " + THINK_CLOSE, "cli_helper", rules("cli_helper"))

    assert "think_residue" in result["anomalies"]


def test_think_blocks_are_stripped_before_inspection():
    result = cfc.inspect_row(
        THINK_OPEN + "plan" + THINK_CLOSE + "mkdir -p build",
        "cli_helper",
        rules("cli_helper"),
    )

    assert result["think_stripped"] is True
    assert result["answer"] == "mkdir -p build"
    assert result["consistent"] is True


def test_gate_failures_are_appended_to_the_anomalies():
    result = cfc.inspect_row("rm -rf /", "cli_helper", rules("cli_helper"))

    assert result["gate_reason"] == "blocked_substring:rm -rf /"
    assert "gate:blocked_substring:rm -rf /" in result["anomalies"]
    assert result["consistent"] is False


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = cfc.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written_with_per_task_counts(tmp_path):
    assert cfc.main(["--mock", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / cfc.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert set(payload["by_task"]) == set(cfc.TASKS)
    assert payload["inconsistent"] >= 1
    assert payload["think_stripped"] >= 1
    assert payload["by_task"]["cli_helper"]["rows"] >= 1


def test_fail_on_inconsistency_sets_the_exit_code(tmp_path):
    assert cfc.main(["--mock", "--output-dir", str(tmp_path)]) == 0
    assert cfc.main(["--mock", "--output-dir", str(tmp_path), "--fail-on-inconsistency"]) == 1


def test_task_subset_skips_other_rows(tmp_path):
    path = write_jsonl(
        tmp_path / "answers.jsonl",
        [
            {"task_id": "cli_helper_v1", "response": "mkdir -p build"},
            {"task_id": "regex_builder_v1", "response": "(a+)+"},
        ],
    )
    out = tmp_path / "out"

    assert cfc.main(["--input-path", str(path), "--tasks", "cli_helper", "--output-dir", str(out)]) == 0

    payload = json.loads((out / cfc.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["rows"] == 1
    assert payload["skipped"] == 1
    assert "regex_builder" not in payload["by_task"]


def test_malformed_jsonl_reports_the_line(tmp_path, capsys):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"task_id": "cli_helper_v1", "response": "find ."}\nnot json\n', encoding="utf-8")

    code = cfc.main(["--input-path", str(path), "--dry-run"])

    assert code == 1
    assert ":2: invalid JSON" in capsys.readouterr().err
