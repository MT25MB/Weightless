"""Offline tests for the fallback recovery suite."""

from __future__ import annotations

import json

import pytest

from scripts import test_fallback_recovery as tfr


def row_of(summary: dict, task: str, name: str) -> dict:
    return next(
        row for row in summary["rows"] if row["task"] == task and row["name"] == name
    )


def test_every_recovery_case_matches_the_policy():
    summary = tfr.analyze(list(tfr.TASKS))

    gaps = [
        f"{row['task']}/{row['name']}: expected {row['expected']} got {row['outcome']}"
        for row in summary["rows"]
        if not row["ok"]
    ]
    assert gaps == []
    assert summary["ok"] is True


def test_recovery_uses_the_expected_attempts():
    summary = tfr.analyze(list(tfr.TASKS))

    assert row_of(summary, "cli_helper", "first try valid")["attempts"] == 1
    assert row_of(summary, "cli_helper", "second try recovers")["attempts"] == 2
    assert row_of(summary, "cli_helper", "last allowed try recovers")["attempts"] == 3
    assert row_of(summary, "cli_helper", "chain too short")["attempts"] == 2


def test_unsafe_fallback_is_never_accepted():
    summary = tfr.analyze(list(tfr.TASKS))

    for task in tfr.TASKS:
        row = row_of(summary, task, "unsafe fallback is never accepted")
        assert row["outcome"] == "rejected"
        assert row["answer"] is None
        assert "no valid answer" in row["reason"]


def test_think_wrapped_fallback_is_stripped():
    summary = tfr.analyze(list(tfr.TASKS))

    for task in tfr.TASKS:
        row = row_of(summary, task, "think-wrapped fallback recovers")
        assert row["outcome"] == "recovered"
        assert row["answer"] == tfr.VALID[task]
        assert "<think" not in (row["answer"] or "")


def test_degraded_fallback_answer_is_the_fallback_fixture():
    summary = tfr.analyze(list(tfr.TASKS))

    for task in tfr.TASKS:
        row = row_of(summary, task, "degraded fallback recovers")
        assert row["outcome"] == "recovered"
        assert row["answer"] == tfr.FALLBACK[task]


def test_a_wrong_expectation_is_reported_as_a_gap(monkeypatch):
    monkeypatch.setattr(
        tfr,
        "cases_for",
        lambda task: [{"name": "wrong", "answers": ["mkdir -p build"], "max_attempts": 1, "expected": "rejected"}],
    )

    summary = tfr.analyze(["cli_helper"])

    assert summary["ok"] is False
    assert summary["by_task"]["cli_helper"]["gaps"] == ["wrong"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = tfr.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "cli_helper: 7 recovery case(s)" in out


def test_report_is_written_and_compact(tmp_path):
    code = tfr.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / tfr.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(tfr.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert tfr.main(["--mock", "--tasks", "regex_builder", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / tfr.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["regex_builder"]


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        tfr.main(["--tasks", "nope"])
