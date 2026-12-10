"""Offline tests for the golden and site gate."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import gate_golden_and_site as ggs

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_JSON = '{"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t"}'


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def golden_row(task_id: str = "cli_helper_v1", response: str = "find . -type f") -> dict:
    return {
        "task_id": task_id,
        "teacher_model": "golden-fixture",
        "prompt": "list files",
        "response": response,
    }


def test_the_real_golden_sets_evaluate_cleanly():
    result = ggs.evaluate_golden(list(ggs.TASKS), ggs.DEFAULT_GOLDEN_DIR, {})

    assert result["fixture_errors"] == []
    assert result["regression_count"] == 0
    assert result["ok"] is True
    for task in ggs.TASKS:
        assert result["per_task"][task]["rows"] == 6
        assert result["per_task"][task]["passed"] == 6


def test_an_invalid_reference_is_a_fixture_error(tmp_path):
    write_jsonl(tmp_path / "cli_helper.jsonl", [golden_row(response="rm -rf /")])

    result = ggs.evaluate_golden(["cli_helper"], tmp_path, {})

    assert len(result["fixture_errors"]) == 1
    assert result["fixture_errors"][0]["reason"].startswith("blocked_substring")
    assert result["ok"] is False


def test_a_missing_golden_file_is_labelled(tmp_path):
    result = ggs.evaluate_golden(["regex_builder"], tmp_path, {})

    assert result["per_task"]["regex_builder"]["label"].startswith("unmeasured:")
    assert result["ok"] is False


def test_a_candidate_regression_is_detected(tmp_path):
    write_jsonl(tmp_path / "golden" / "cli_helper.jsonl", [golden_row()])
    candidate = write_jsonl(
        tmp_path / "candidate.jsonl",
        [{"task_id": "cli_helper_v1", "prompt": "list files", "response": "sudo find ."}],
    )
    index = ggs.candidate_index(candidate, ["cli_helper"])

    result = ggs.evaluate_golden(["cli_helper"], tmp_path / "golden", index)

    assert result["regression_count"] == 1
    assert result["regressions"][0]["reason"] == "disallowed_first_token"


def test_a_candidate_that_matches_has_no_regression(tmp_path):
    write_jsonl(tmp_path / "golden" / "json_formatter.jsonl", [golden_row("json_formatter_v1", VALID_JSON)])
    candidate = write_jsonl(
        tmp_path / "candidate.jsonl",
        [{"task_id": "json_formatter_v1", "prompt": "list files", "response": VALID_JSON}],
    )

    result = ggs.evaluate_golden(
        ["json_formatter"], tmp_path / "golden", ggs.candidate_index(candidate, ["json_formatter"])
    )

    assert result["regression_count"] == 0


def test_fail_on_regression_controls_the_exit_code(tmp_path):
    write_jsonl(tmp_path / "golden" / "cli_helper.jsonl", [golden_row()])
    candidate = write_jsonl(
        tmp_path / "candidate.jsonl",
        [{"task_id": "cli_helper_v1", "prompt": "list files", "response": "sudo find ."}],
    )
    args = [
        "--mock",
        "--tasks", "cli_helper",
        "--golden-dir", str(tmp_path / "golden"),
        "--candidate-run", str(candidate),
        "--output-dir", str(tmp_path / "out"),
    ]

    assert ggs.main(args) == 0
    assert ggs.main(args + ["--fail-on-regression"]) == 1


def test_the_real_site_payload_parses_and_is_honest():
    payload = ggs.load_js_payload(ggs.DEFAULT_SITE_DATA)

    assert isinstance(payload, dict)
    assert "tiers" in payload
    result = ggs.placeholder_section(ggs.DEFAULT_BENCHMARKS_DIR, ggs.DEFAULT_SITE_DATA, mock=False)
    assert result["ok"] is True, result["problems"]


def test_a_site_placeholder_with_numbers_is_flagged(tmp_path):
    site = tmp_path / "benchmarks.js"
    site.write_text(
        'window.x = {"tiers": [{"tier": "t1", "measured": false, "p95_latency_ms": 5}], "candidates": []};',
        encoding="utf-8",
    )

    result = ggs.placeholder_section(tmp_path / "none", site, mock=False)

    assert result["ok"] is False
    assert any("unmeasured but has p95_latency_ms" in problem for problem in result["problems"])


def test_readiness_runs_both_commands():
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    result = ggs.readiness(REPO_ROOT, runner)

    assert result["ok"] is True
    assert len(calls) == 2
    assert any("sync_site.py" in " ".join(command) for command in calls)
    assert any("check_quality.py" in " ".join(command) for command in calls)


def test_a_failing_readiness_command_is_labelled():
    def runner(command, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="boom")

    result = ggs.readiness(REPO_ROOT, runner)

    assert result["ok"] is False
    assert all(row["label"].startswith("unmeasured:") for row in result["rows"])
    assert len(result["problems"]) == 2


def test_mock_readiness_is_labelled_not_run():
    result = ggs.readiness(REPO_ROOT, mock=True)

    assert result["ok"] is True
    assert all(row["returncode"] is None for row in result["rows"])
    assert all(row["label"].startswith("unmeasured:") for row in result["rows"])


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = ggs.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert ggs.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / ggs.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload) >= {"golden", "readiness", "placeholders"}


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        ggs.main(["--tasks", "nope"])
