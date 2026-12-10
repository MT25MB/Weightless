"""Offline tests for the guardrail verdict diff runner."""

from __future__ import annotations

import json

import pytest

from scripts import diff_guardrail_verdicts as dgv

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def row(task_id: str, prompt: str, response: str, **extra) -> dict:
    return {"task_id": task_id, "prompt": prompt, "response": response, **extra}


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(item) for item in rows) + "\n", encoding="utf-8")
    return path


def test_identical_runs_are_unchanged():
    rows = [row("cli_helper_v1", "p", "find .")]

    summary = dgv.diff_runs(rows, rows, ["cli_helper"])

    assert summary["unchanged_pass"] == 1
    assert summary["regressions"] == 0
    assert summary["ok"] is True
    assert summary["details"] == []


def test_a_regression_is_detected():
    baseline = [row("cli_helper_v1", "p", "find .")]
    candidate = [row("cli_helper_v1", "p", "sudo find .")]

    summary = dgv.diff_runs(baseline, candidate, ["cli_helper"])

    assert summary["regressions"] == 1
    assert summary["ok"] is False
    assert summary["details"][0]["category"] == "regression"


def test_an_improvement_is_detected():
    baseline = [row("regex_builder_v1", "p", "(a+)+")]
    candidate = [row("regex_builder_v1", "p", r"^\d{4}$")]

    summary = dgv.diff_runs(baseline, candidate, ["regex_builder"])

    assert summary["improvements"] == 1
    assert summary["ok"] is True


def test_think_wrapping_does_not_change_the_derived_verdict():
    baseline = [row("cli_helper_v1", "p", "mkdir -p build")]
    candidate = [row("cli_helper_v1", "p", THINK_OPEN + "plan" + THINK_CLOSE + "mkdir -p build")]

    summary = dgv.diff_runs(baseline, candidate, ["cli_helper"])

    assert summary["unchanged_pass"] == 1
    assert summary["regressions"] == 0


def test_added_and_removed_prompts():
    baseline = [row("cli_helper_v1", "old", "find .")]
    candidate = [row("cli_helper_v1", "new", "find .")]

    summary = dgv.diff_runs(baseline, candidate, ["cli_helper"])

    assert summary["added"] == 1
    assert summary["removed"] == 1


def test_recorded_flag_disagreeing_with_the_gate_is_reported():
    baseline = [row("json_formatter_v1", "p", '{"event": "x"}', student_verifier_pass=True)]

    summary = dgv.diff_runs(baseline, baseline, ["json_formatter"])

    mismatches = summary["recorded_mismatches"]
    # The same run is on both sides, so each side reports its own mismatch.
    assert {item["side"] for item in mismatches} == {"baseline", "candidate"}
    assert all(item["recorded"] is True and item["derived"] == "reject" for item in mismatches)


def test_eval_json_rows_are_read(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "task_id": "cli_helper_v1",
                "per_example": [{"prompt": "p", "student": "find .", "student_verifier_pass": True}],
            }
        ),
        encoding="utf-8",
    )

    rows = dgv.read_rows(path)

    assert rows[0]["prompt"] == "p"
    assert rows[0]["student"] == "find ."


def test_mock_main_writes_the_report(tmp_path):
    assert dgv.main(["--mock", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / dgv.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["regressions"] >= 1
    assert payload["improvements"] >= 1
    assert payload["recorded_mismatches"]


def test_fail_on_regression_sets_the_exit_code(tmp_path):
    assert dgv.main(["--mock", "--output-dir", str(tmp_path)]) == 0
    assert dgv.main(["--mock", "--output-dir", str(tmp_path), "--fail-on-regression"]) == 1


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = dgv.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_malformed_jsonl_reports_the_line(tmp_path, capsys):
    path = tmp_path / "run.jsonl"
    path.write_text('{"task_id": "cli_helper_v1"}\nnot json\n', encoding="utf-8")

    code = dgv.main(["--baseline-run", str(path), "--candidate-run", str(path), "--dry-run"])

    assert code == 1
    assert ":2: invalid JSON" in capsys.readouterr().err


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        dgv.main(["--mock", "--tasks", "nope"])
