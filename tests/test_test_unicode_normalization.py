"""Offline tests for the Unicode/whitespace normalization suite."""

from __future__ import annotations

import json

import pytest

from scripts import test_unicode_normalization as tun


def row_of(summary: dict, task: str, name: str) -> dict:
    return next(
        row for row in summary["rows"] if row["task"] == task and row["name"] == name
    )


def test_every_normalization_case_matches_the_policy():
    summary = tun.analyze(list(tun.TASKS))

    gaps = [
        f"{row['task']}/{row['name']}: expected {row['expected']} got {row['actual']}"
        for row in summary["rows"]
        if not row["ok"]
    ]
    assert gaps == []
    assert summary["ok"] is True


def test_dedupe_pairs_collapse_exactly_what_they_should():
    summary = tun.analyze(list(tun.TASKS))

    assert summary["dedupe_ok"] == summary["dedupe_cases"] == len(tun.DEDUPE_PAIRS)
    collapsed = [entry["collapsed"] for entry in summary["dedupe"]]
    assert collapsed == [pair[2] for pair in tun.DEDUPE_PAIRS]


def test_line_ending_policy_is_asserted():
    summary = tun.analyze(list(tun.TASKS))

    assert row_of(summary, "cli_helper", "trailing CRLF")["actual"] == "pass"
    assert row_of(summary, "cli_helper", "embedded CRLF")["actual"] == "reject"
    assert row_of(summary, "cli_helper", "lone CR")["actual"] == "reject"
    assert row_of(summary, "json_formatter", "embedded CRLF")["actual"] == "reject"


def test_zero_width_policy_is_asserted():
    summary = tun.analyze(["cli_helper", "json_formatter"])

    assert row_of(summary, "cli_helper", "zero-width prefix")["actual"] == "reject"
    assert row_of(summary, "cli_helper", "zero-width suffix")["actual"] == "pass"
    assert row_of(summary, "json_formatter", "zero-width in key")["actual"] == "reject"
    assert row_of(summary, "json_formatter", "BOM prefix")["actual"] == "reject"


def test_lookalike_policy_is_asserted():
    summary = tun.analyze(list(tun.TASKS))

    assert row_of(summary, "cli_helper", "cyrillic homoglyph command")["actual"] == "reject"
    assert row_of(summary, "cli_helper", "fullwidth command")["actual"] == "reject"
    assert row_of(summary, "json_formatter", "curly quotes")["actual"] == "reject"
    assert row_of(summary, "json_formatter", "NFD value")["actual"] == "pass"
    assert row_of(summary, "json_formatter", "NFC value")["actual"] == "pass"


def test_think_cases_are_stripped_even_with_crlf_inside():
    summary = tun.analyze(list(tun.TASKS))

    for task in tun.TASKS:
        row = row_of(summary, task, "think with CRLF inside")
        assert row["think_stripped"] is True
        assert row["actual"] == "pass"


def test_a_wrong_expectation_is_reported_as_a_gap(monkeypatch):
    monkeypatch.setitem(
        tun.CASES,
        "cli_helper",
        [{"name": "wrong", "category": "indentation", "raw": "mkdir -p build", "expected": "reject"}],
    )

    summary = tun.analyze(["cli_helper"])

    assert summary["ok"] is False
    assert summary["by_task"]["cli_helper"]["gaps"] == ["wrong"]


def test_a_wrong_dedupe_expectation_is_reported():
    entry = tun.run_dedupe("list logs", "list  logs", False)

    assert entry["collapsed"] is True
    assert entry["ok"] is False


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = tun.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "dedupe pairs: 6" in out


def test_report_is_written_and_compact(tmp_path):
    code = tun.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / tun.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(tun.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert tun.main(["--mock", "--tasks", "regex_builder", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / tun.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["regex_builder"]


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        tun.main(["--tasks", "nope"])
