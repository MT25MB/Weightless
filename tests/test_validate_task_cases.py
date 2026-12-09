"""Offline tests for the JSONL task-case validator."""

from __future__ import annotations

import json

from scripts import validate_task_cases as vtc

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def case(task_id: str, response: str, **extra) -> dict:
    return {
        "task_id": task_id,
        "teacher_model": "t",
        "prompt": "p",
        "response": response,
        **extra,
    }


def write_cases(path, rows):
    path.write_text(
        "\n".join(row if isinstance(row, str) else json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_all_valid_cases(tmp_path):
    path = write_cases(
        tmp_path / "cases.jsonl",
        [
            case("cli_helper_v1", "mkdir -p build"),
            case(
                "json_formatter_v1",
                '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
            ),
            case("regex_builder_v1", r"^\d{4}$"),
        ],
    )

    summary = vtc.validate_file(path, list(vtc.TASKS))

    assert summary["total"] == 3
    assert summary["invalid"] == 0


def test_malformed_records_are_reported_with_lines(tmp_path):
    path = write_cases(
        tmp_path / "cases.jsonl",
        [
            case("cli_helper_v1", "find . -type f"),
            "not json",
            {"task_id": "cli_helper_v1", "prompt": "p", "response": "find . -type f"},
            case("cli_helper_v1", "rm -rf /"),
            case("json_formatter_v1", "not json"),
            case("regex_builder_v1", "[unclosed"),
            case("regex_builder_v1", "(a+)+"),
            case("unknown_v1", "x"),
        ],
    )

    summary = vtc.validate_file(path, list(vtc.TASKS))
    reasons = {(record["line"], record["reason"]) for record in summary["records"]}

    assert summary["invalid"] == 7
    assert any(line == 2 and reason.startswith("invalid_json") for line, reason in reasons)
    assert (3, "missing_field:teacher_model") in reasons
    assert (4, "blocked_substring:rm -rf /") in reasons
    assert (5, "invalid_json") in reasons
    assert (6, "invalid_regex") in reasons
    assert (7, "catastrophic_backtracking") in reasons
    assert (8, "unknown_task") in reasons
    by_line = {record["line"]: record["task"] for record in summary["records"]}
    assert by_line[4] == "cli_helper"
    assert by_line[6] == "regex_builder"


def test_think_blocks_are_stripped(tmp_path):
    path = write_cases(
        tmp_path / "cases.jsonl",
        [case("cli_helper_v1", THINK_OPEN + "plan" + THINK_CLOSE + "find . -type f")],
    )

    summary = vtc.validate_file(path, ["cli_helper"])

    assert summary["invalid"] == 0
    assert summary["think_stripped"] == 1


def test_rows_for_unrequested_tasks_are_skipped(tmp_path):
    path = write_cases(
        tmp_path / "cases.jsonl",
        [case("cli_helper_v1", "find ."), case("regex_builder_v1", r"^a$")],
    )

    summary = vtc.validate_file(path, ["cli_helper"])

    assert summary["total"] == 2
    assert summary["skipped"] == 1
    assert summary["invalid"] == 0


def test_fail_on_invalid_sets_the_exit_code(tmp_path):
    path = write_cases(tmp_path / "cases.jsonl", [case("cli_helper_v1", "rm -rf /")])

    assert vtc.main(["--input-path", str(path)]) == 0
    assert vtc.main(["--input-path", str(path), "--fail-on-invalid"]) == 1


def test_dry_run_never_fails(tmp_path, capsys):
    path = write_cases(tmp_path / "cases.jsonl", [case("cli_helper_v1", "rm -rf /")])

    assert vtc.main(["--input-path", str(path), "--fail-on-invalid", "--dry-run"]) == 0

    assert "[dry-run]" in capsys.readouterr().out
