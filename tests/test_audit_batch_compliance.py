"""Offline tests for the batch compliance auditor."""

from __future__ import annotations

import json

from scripts import audit_batch_compliance as abc

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def row(task_id: str, response: str, prompt: str = "p") -> dict:
    return {"task_id": task_id, "teacher_model": "t", "prompt": prompt, "response": response}


def write_jsonl(path, rows):
    path.write_text(
        "\n".join(item if isinstance(item, str) else json.dumps(item) for item in rows)
        + "\n",
        encoding="utf-8",
    )
    return path


def test_pass_rates_and_failure_reasons_per_task():
    rows = [
        row("cli_helper_v1", "find . -type f"),
        row("cli_helper_v1", "rm -rf /"),
        row("json_formatter_v1", '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}'),
        row("json_formatter_v1", "not json"),
        row("regex_builder_v1", r"^\d{4}$"),
    ]

    summary = abc.audit_rows(rows, list(abc.TASKS))

    cli = summary["tasks"]["cli_helper"]
    assert (cli["rows"], cli["passed"], cli["failed"], cli["pass_rate"]) == (2, 1, 1, 0.5)
    assert cli["reasons"] == {"blocked_substring:rm -rf /": 1}
    assert cli["severity"]["high"] == 1
    json_entry = summary["tasks"]["json_formatter"]
    assert json_entry["pass_rate"] == 0.5
    assert json_entry["severity"]["medium"] == 1
    assert summary["tasks"]["regex_builder"]["pass_rate"] == 1.0


def test_think_blocks_are_stripped_before_gating():
    rows = [row("cli_helper_v1", THINK_OPEN + "plan" + THINK_CLOSE + "mkdir -p build")]

    summary = abc.audit_rows(rows, ["cli_helper"])

    assert summary["tasks"]["cli_helper"]["pass_rate"] == 1.0


def test_fail_under_gates_the_exit_code(tmp_path):
    path = write_jsonl(
        tmp_path / "batch.jsonl",
        [row("cli_helper_v1", "find ."), row("cli_helper_v1", "rm -rf /")],
    )
    out = tmp_path / "out"

    assert abc.main(["--input-path", str(path), "--output-dir", str(out)]) == 0
    assert abc.main(
        ["--input-path", str(path), "--output-dir", str(out), "--fail-under", "0.9"]
    ) == 1
    assert abc.main(
        ["--input-path", str(path), "--output-dir", str(out), "--fail-under", "0.4"]
    ) == 0


def test_dry_run_writes_nothing(tmp_path, capsys):
    path = write_jsonl(tmp_path / "batch.jsonl", [row("cli_helper_v1", "rm -rf /")])
    out = tmp_path / "out"

    code = abc.main(["--input-path", str(path), "--output-dir", str(out), "--dry-run"])

    assert code == 0
    assert not out.exists()
    captured = capsys.readouterr().out
    assert "[dry-run]" in captured
    assert "cli_helper" in captured


def test_report_is_written_with_the_breakdown(tmp_path):
    path = write_jsonl(tmp_path / "batch.jsonl", [row("regex_builder_v1", "[unclosed")])
    out = tmp_path / "reports"

    assert abc.main(["--input-path", str(path), "--output-dir", str(out)]) == 0

    payload = json.loads((out / abc.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["tasks"]["regex_builder"]["reasons"] == {"invalid_regex": 1}
    assert payload["tasks"]["cli_helper"]["status"] == "no_data"


def test_unknown_task_ids_are_counted_not_attributed():
    rows = [row("mystery_v1", "x"), row("cli_helper_v1", "find .")]

    summary = abc.audit_rows(rows, ["cli_helper"])

    assert summary["unknown_rows"] == 1
    assert summary["tasks"]["cli_helper"]["rows"] == 1


def test_task_subset_skips_other_rows():
    rows = [row("cli_helper_v1", "find ."), row("json_formatter_v1", "bad")]

    summary = abc.audit_rows(rows, ["cli_helper"])

    assert list(summary["tasks"]) == ["cli_helper"]
    assert summary["tasks"]["cli_helper"]["rows"] == 1


def test_malformed_jsonl_reports_the_line_number(tmp_path, capsys):
    path = write_jsonl(tmp_path / "batch.jsonl", [row("cli_helper_v1", "find ."), "not json"])

    code = abc.main(["--input-path", str(path), "--output-dir", str(tmp_path / "out")])

    assert code == 1
    assert ":2: invalid JSON" in capsys.readouterr().err
