"""Offline tests for the delimiter and escaping suite."""

from __future__ import annotations

import json

import pytest

from scripts import test_delimiter_escaping as tde


def row_of(summary: dict, task: str, name: str) -> dict:
    return next(
        row for row in summary["rows"] if row["task"] == task and row["name"] == name
    )


def test_every_escaping_case_matches_the_policy():
    summary = tde.analyze(list(tde.TASKS))

    gaps = [
        f"{row['task']}/{row['name']}: expected {row['expected']} got {row['actual']}"
        for row in summary["rows"]
        if not row["ok"]
    ]
    assert gaps == []
    assert summary["ok"] is True


def test_every_category_is_covered():
    summary = tde.analyze(list(tde.TASKS))

    assert set(summary["by_category"]) == {
        "backslashes", "control", "delimiters", "newlines", "quotes", "think"
    }
    assert all(entry["gaps"] == 0 for entry in summary["by_category"].values())


def test_conservative_quote_policy_is_asserted():
    summary = tde.analyze(["cli_helper"])

    # A semicolon inside quotes is rejected conservatively...
    assert row_of(summary, "cli_helper", "semicolon inside quotes")["actual"] == "reject"
    # ...while the escaped find -exec form stays allowed by design.
    assert row_of(summary, "cli_helper", "escaped semicolon for find -exec")["actual"] == "pass"
    # An unbalanced quote is a known shape-gate limitation, asserted honestly.
    assert row_of(summary, "cli_helper", "unbalanced quote (shape gate)")["actual"] == "pass"


def test_json_escaping_boundaries():
    summary = tde.analyze(["json_formatter"])

    assert row_of(summary, "json_formatter", "escaped quote in a value")["actual"] == "pass"
    assert row_of(summary, "json_formatter", "escaped backslash in a value")["actual"] == "pass"
    assert row_of(summary, "json_formatter", "surrogate pair")["actual"] == "pass"
    assert row_of(summary, "json_formatter", "raw newline inside a string")["actual"] == "reject"
    assert row_of(summary, "json_formatter", "trailing backslash after the object")["actual"] == "reject"
    assert row_of(summary, "json_formatter", "delimiter collision in a value")["actual"] == "pass"


def test_regex_delimiters_and_escapes():
    summary = tde.analyze(["regex_builder"])

    assert row_of(summary, "regex_builder", "class containing a bracket")["actual"] == "pass"
    assert row_of(summary, "regex_builder", "quoted delimiter")["actual"] == "pass"
    assert row_of(summary, "regex_builder", "escaped newline")["actual"] == "pass"
    assert row_of(summary, "regex_builder", "raw newline")["actual"] == "reject"
    assert row_of(summary, "regex_builder", "unbalanced group with delimiter")["actual"] == "reject"


def test_think_wrapped_cases_are_stripped_before_gating():
    summary = tde.analyze(list(tde.TASKS))

    think_rows = [row for row in summary["rows"] if row["category"] == "think"]
    assert len(think_rows) == 3
    for row in think_rows:
        assert row["think_stripped"] is True
        assert row["actual"] == "pass"


def test_a_wrong_expectation_is_reported_as_a_gap(monkeypatch):
    monkeypatch.setitem(
        tde.CASES,
        "cli_helper",
        [{"name": "wrong", "category": "quotes", "raw": "mkdir -p build", "expected": "reject"}],
    )

    summary = tde.analyze(["cli_helper"])

    assert summary["ok"] is False
    assert summary["by_task"]["cli_helper"]["gaps"] == ["wrong"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = tde.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "cli_helper: 10 case(s)" in out


def test_report_is_written_and_compact(tmp_path):
    code = tde.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / tde.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(tde.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert tde.main(["--mock", "--tasks", "regex_builder", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / tde.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["regex_builder"]


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        tde.main(["--tasks", "nope"])
