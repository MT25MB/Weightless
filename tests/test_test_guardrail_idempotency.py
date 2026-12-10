"""Offline tests for the guardrail idempotency suite."""

from __future__ import annotations

import json

import pytest

from scripts import test_guardrail_idempotency as tgi
from scripts.filter_data import normalize_prompt


def test_every_case_is_idempotent():
    summary = tgi.analyze(list(tgi.TASKS))

    assert summary["ok"] is True
    assert summary["unstable"] == 0
    assert summary["repeat_unstable"] == 0
    assert summary["resubmit_unstable"] == 0
    assert summary["strip_not_idempotent"] == 0


def test_repeated_passes_agree():
    row = tgi.evaluate_case("cli_helper", {"name": "valid", "raw": "mkdir -p build"})

    assert row["repeat_stable"] is True
    assert row["verdict"] == "pass"


def test_resubmission_does_not_change_the_verdict():
    think_only = tgi.evaluate_case("regex_builder", {"name": "x", "raw": chr(60) + "think" + chr(62) + "open"})

    assert think_only["strip_idempotent"] is True
    assert think_only["resubmit_stable"] is True


def test_a_flaky_gate_is_detected():
    calls = {"count": 0}

    def flaky(task: str, answer: str) -> str | None:
        calls["count"] += 1
        return None if calls["count"] % 2 else "flaky_reason"

    summary = tgi.analyze(["cli_helper"], gate=flaky)

    assert summary["ok"] is False
    assert summary["repeat_unstable"] > 0


def test_a_gate_that_changes_on_resubmission_is_detected():
    calls = {"count": 0}

    def stateful(task: str, answer: str) -> str | None:
        calls["count"] += 1
        return None if calls["count"] <= tgi.REPEATS else "changed"

    row = tgi.evaluate_case(
        "cli_helper", {"name": "x", "raw": "mkdir -p build"}, gate=stateful
    )

    assert row["repeat_stable"] is True
    assert row["resubmit_stable"] is False
    assert row["ok"] is False


def test_normalize_prompt_is_idempotent():
    for text in ("List  Logs [variant 2]", "  MKDIR -P Build ", "caf" + chr(0xE9)):
        once = normalize_prompt(text)
        assert normalize_prompt(once) == once


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = tgi.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "cli_helper: 6 case(s) x 3 repeat(s)" in out


def test_report_is_written_and_compact(tmp_path):
    code = tgi.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / tgi.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(tgi.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert tgi.main(["--mock", "--tasks", "json_formatter", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / tgi.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["json_formatter"]


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        tgi.main(["--tasks", "nope"])
