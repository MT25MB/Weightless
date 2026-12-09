"""Offline tests for the guardrail drift tester."""

from __future__ import annotations

import json

import pytest

from scripts import test_guardrail_drift as tgd


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def detail(summary: dict, prompt: str) -> dict:
    return next(row for row in summary["details"] if row["prompt"] == prompt)


def test_mock_drift_counts():
    summary = tgd.compare_runs(tgd.MOCK_BASELINE, tgd.MOCK_CANDIDATE, list(tgd.TASKS))

    assert summary["rows"] == 7
    assert summary["regressions"] == 3
    assert summary["recoveries"] == 1
    assert summary["new"] == 1
    assert summary["removed"] == 1
    assert summary["drift"] is True
    cli = summary["by_task"]["cli_helper"]
    assert cli["pairs"] == 3
    assert cli["regressions"] == 1
    assert cli["recoveries"] == 1
    assert cli["baseline_pass_rate"] == 0.667
    assert cli["candidate_pass_rate"] == 0.667
    assert cli["delta"] == 0.0


def test_think_blocks_are_stripped_before_gating():
    summary = tgd.compare_runs(tgd.MOCK_BASELINE, tgd.MOCK_CANDIDATE, list(tgd.TASKS))

    row = detail(summary, "list logs")
    assert row["category"] == "stable_pass"
    assert row["candidate"]["think_stripped"] is True
    assert "<think" not in row["candidate"]["answer"]
    assert summary["think_stripped"] == 1


def test_regressions_and_recoveries_are_classified():
    summary = tgd.compare_runs(tgd.MOCK_BASELINE, tgd.MOCK_CANDIDATE, list(tgd.TASKS))

    regression = detail(summary, "make dir")
    assert regression["category"] == "regression"
    assert regression["baseline"]["passed"] is True
    assert regression["candidate"]["reason"].startswith("blocked_substring")
    recovery = detail(summary, "bad one")
    assert recovery["category"] == "recovery"
    assert recovery["baseline"]["passed"] is False
    assert recovery["candidate"]["passed"] is True


def test_new_and_removed_prompts_are_reported():
    summary = tgd.compare_runs(tgd.MOCK_BASELINE, tgd.MOCK_CANDIDATE, list(tgd.TASKS))

    assert detail(summary, "new one")["category"] == "new"
    assert "baseline" not in detail(summary, "new one")
    assert "candidate" in detail(summary, "new one")
    assert detail(summary, "drop me")["category"] == "removed"
    assert "candidate" not in detail(summary, "drop me")


def test_identical_runs_have_no_drift():
    summary = tgd.compare_runs(tgd.MOCK_BASELINE, tgd.MOCK_BASELINE, list(tgd.TASKS))

    assert summary["drift"] is False
    assert summary["regressions"] == 0
    assert all(
        row["category"] in {"stable_pass", "stable_reject"} for row in summary["details"]
    )


def test_tasks_filter():
    summary = tgd.compare_runs(tgd.MOCK_BASELINE, tgd.MOCK_CANDIDATE, ["cli_helper"])

    assert list(summary["by_task"]) == ["cli_helper"]
    assert all(row["task"] == "cli_helper" for row in summary["details"])


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = tgd.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "drift=yes" in out


def test_report_is_written_and_compact(tmp_path):
    code = tgd.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / tgd.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["drift"] is True
    assert set(payload["by_task"]) == set(tgd.TASKS)
    assert path.stat().st_size < 50_000


def test_fail_on_regression_sets_the_exit_code(tmp_path):
    assert tgd.main(["--mock", "--output-dir", str(tmp_path)]) == 0
    assert tgd.main(["--mock", "--output-dir", str(tmp_path), "--fail-on-regression"]) == 1


def test_file_inputs_are_used(tmp_path):
    baseline = write_jsonl(
        tmp_path / "baseline.jsonl",
        [{"task_id": "cli_helper_v1", "prompt": "p", "response": "find ."}],
    )
    candidate = write_jsonl(
        tmp_path / "candidate.jsonl",
        [{"task_id": "cli_helper_v1", "prompt": "p", "response": "sudo find ."}],
    )

    assert tgd.main(
        ["--baseline-path", str(baseline), "--candidate-path", str(candidate),
         "--output-dir", str(tmp_path / "out")]
    ) == 0

    payload = json.loads((tmp_path / "out" / tgd.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["regressions"] == 1
    assert payload["mock"] is False


def test_malformed_jsonl_reports_the_line(tmp_path, capsys):
    path = tmp_path / "run.jsonl"
    path.write_text('{"task_id": "cli_helper_v1"}\nnot json\n', encoding="utf-8")

    code = tgd.main(["--baseline-path", str(path), "--candidate-path", str(path), "--dry-run"])

    assert code == 1
    assert ":2: invalid JSON" in capsys.readouterr().err


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        tgd.main(["--mock", "--tasks", "nope"])
