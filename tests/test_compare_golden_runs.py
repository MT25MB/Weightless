"""Offline tests for the golden-run comparator."""

from __future__ import annotations

import json

import pytest

from scripts import compare_golden_runs as cgr

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def row(task_id: str, prompt: str, response: str) -> dict:
    return {"task_id": task_id, "prompt": prompt, "response": response}


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_exact_and_normalized_matches():
    golden = [row("cli_helper_v1", "p1", "find . -type f"), row("cli_helper_v1", "p2", "mkdir -p build")]
    candidate = [
        row("cli_helper_v1", "p1", "find . -type f"),
        row("cli_helper_v1", "p2", THINK_OPEN + "plan" + THINK_CLOSE + "mkdir  -p  build"),
    ]

    summary = cgr.compare_rows(golden, candidate, ["cli_helper"])

    assert summary["exact"] == 1
    assert summary["normalized"] == 1
    assert summary["mismatched"] == 0
    assert summary["agreement_rate"] == 1.0


def test_mismatch_is_reported():
    golden = [row("cli_helper_v1", "p", "find . -type f")]
    candidate = [row("cli_helper_v1", "p", "find . -name '*.log'")]

    detail = cgr.compare_rows(golden, candidate, ["cli_helper"])["details"][0]

    assert detail["status"] == "mismatch"
    assert detail["regression"] is False


def test_regression_when_reference_passes_and_candidate_fails():
    golden = [row("json_formatter_v1", "p", '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}')]
    candidate = [row("json_formatter_v1", "p", '{"event": "x"}')]

    summary = cgr.compare_rows(golden, candidate, ["json_formatter"])

    assert summary["regressions"] == 1
    assert summary["by_task"]["json_formatter"]["regressions"] == 1
    assert summary["details"][0]["candidate_reason"] == "missing_key:user"


def test_improvement_and_fixture_error_when_reference_fails():
    golden = [row("json_formatter_v1", "p", '{"event": "x"}')]
    candidate = [
        row("json_formatter_v1", "p", '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}')
    ]

    summary = cgr.compare_rows(golden, candidate, ["json_formatter"])

    assert summary["improvements"] == 1
    assert summary["regressions"] == 0
    assert summary["fixture_errors"] == [
        {"task": "json_formatter", "prompt": "p", "reason": "missing_key:user"}
    ]


def test_missing_candidate_rows_are_labelled():
    golden = [row("regex_builder_v1", "p", r"^\d{4}$")]

    summary = cgr.compare_rows(golden, [], ["regex_builder"])

    detail = summary["details"][0]
    assert detail["status"] == "missing"
    assert detail["label"].startswith("unmeasured:")
    assert summary["missing"] == 1


def test_duplicate_candidate_rows_keep_the_first():
    golden = [row("cli_helper_v1", "p", "find .")]
    candidate = [row("cli_helper_v1", "p", "find ."), row("cli_helper_v1", "p", "rm -rf /")]

    summary = cgr.compare_rows(golden, candidate, ["cli_helper"])

    assert summary["candidate_counts"]["duplicates"] == 1
    assert summary["details"][0]["candidate"] == "find ."


def test_tasks_filter_skips_other_rows():
    golden = [row("cli_helper_v1", "a", "find ."), row("regex_builder_v1", "b", r"^\d{4}$")]
    candidate = [row("cli_helper_v1", "a", "find .")]

    summary = cgr.compare_rows(golden, candidate, ["cli_helper"])

    assert summary["rows"] == 1
    assert summary["skipped_golden"] == 1
    assert list(summary["by_task"]) == ["cli_helper"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = cgr.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "golden compare:" in out


def test_mock_report_has_expected_deltas(tmp_path):
    assert cgr.main(["--mock", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / cgr.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["rows"] == 5
    assert payload["exact"] == 2
    assert payload["normalized"] == 1
    assert payload["missing"] == 1
    assert payload["regressions"] == 1
    assert payload["by_task"]["cli_helper"]["agreement_rate"] == 1.0


def test_fail_on_regression_sets_the_exit_code(tmp_path):
    assert cgr.main(["--mock", "--output-dir", str(tmp_path)]) == 0
    assert cgr.main(["--mock", "--output-dir", str(tmp_path), "--fail-on-regression"]) == 1


def test_file_paths_are_used(tmp_path):
    golden = write_jsonl(tmp_path / "golden.jsonl", [row("cli_helper_v1", "p", "find .")])
    candidate = write_jsonl(tmp_path / "candidate.jsonl", [row("cli_helper_v1", "p", "find .")])
    out = tmp_path / "out"

    assert cgr.main(
        ["--golden-path", str(golden), "--candidate-path", str(candidate), "--output-dir", str(out)]
    ) == 0

    payload = json.loads((out / cgr.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["exact"] == 1
    assert payload["mock"] is False


def test_malformed_jsonl_reports_the_line(tmp_path, capsys):
    golden = tmp_path / "golden.jsonl"
    golden.write_text('{"task_id": "cli_helper_v1"}\nnot json\n', encoding="utf-8")

    code = cgr.main(["--golden-path", str(golden), "--candidate-path", str(golden), "--dry-run"])

    assert code == 1
    assert ":2: invalid JSON" in capsys.readouterr().err


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        cgr.main(["--mock", "--tasks", "nope"])
