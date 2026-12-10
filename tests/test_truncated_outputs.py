"""Offline tests for the truncated-output suite."""

from __future__ import annotations

import json

import pytest

from scripts import test_truncated_outputs as tto


def row_of(summary: dict, task: str, name: str) -> dict:
    return next(
        row for row in summary["rows"] if row["task"] == task and row["name"] == name
    )


def test_every_truncation_case_matches_the_policy():
    summary = tto.analyze(list(tto.TASKS))

    gaps = [
        f"{row['task']}/{row['name']}: expected {row['expected']} got {row['actual']}"
        for row in summary["rows"]
        if not row["ok"]
    ]
    assert gaps == []
    assert summary["ok"] is True
    assert summary["cases"] == len(tto.TASKS) * len(tto.PATTERNS)


def test_every_truncation_pattern_is_used():
    summary = tto.analyze(list(tto.TASKS))

    assert set(summary["by_pattern"]) == {name for name, _ in tto.PATTERNS}
    assert all(entry["gaps"] == 0 for entry in summary["by_pattern"].values())


def test_think_prefixes_are_stripped_before_gating():
    summary = tto.analyze(list(tto.TASKS))

    for task in tto.TASKS:
        entry = row_of(summary, task, "think_prefix_full")
        assert entry["think_stripped"] is True
        assert entry["actual"] == "pass"


def test_think_only_and_empty_are_rejected():
    summary = tto.analyze(list(tto.TASKS))

    for task in tto.TASKS:
        assert row_of(summary, task, "think_only")["actual"] == "reject"
        assert row_of(summary, task, "think_only")["reason"] == "empty_response"
        assert row_of(summary, task, "empty")["actual"] == "reject"


def test_an_answer_inside_an_unclosed_think_block_is_rejected():
    summary = tto.analyze(list(tto.TASKS))

    for task in tto.TASKS:
        entry = row_of(summary, task, "think_then_half")
        assert entry["actual"] == "reject"


def test_json_truncations_are_rejected():
    summary = tto.analyze(["json_formatter"])

    for name in ("half", "drop_last_token", "cut_last_char"):
        assert row_of(summary, "json_formatter", name)["actual"] == "reject"


def test_safe_cli_truncations_stay_accepted():
    summary = tto.analyze(["cli_helper"])

    for name in ("half", "drop_last_token", "cut_last_char"):
        assert row_of(summary, "cli_helper", name)["actual"] == "pass"


def test_per_task_counts_roll_up():
    summary = tto.analyze(["cli_helper", "regex_builder"])

    for entry in summary["by_task"].values():
        assert entry["cases"] == len(tto.PATTERNS)
        assert entry["passed"] + entry["rejected"] == entry["cases"]
    assert summary["passed"] + summary["rejected"] == summary["cases"]


def test_a_wrong_expectation_is_reported_as_a_gap(monkeypatch):
    monkeypatch.setitem(tto.EXPECTED["cli_helper"], "half", "reject")

    summary = tto.analyze(["cli_helper"])

    assert summary["ok"] is False
    assert summary["by_task"]["cli_helper"]["gaps"] == ["half"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = tto.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "cli_helper: 8 truncation patterns" in out


def test_report_is_written_and_compact(tmp_path):
    code = tto.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / tto.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(tto.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert tto.main(["--mock", "--tasks", "json_formatter", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / tto.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["json_formatter"]


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        tto.main(["--tasks", "nope"])
