"""Offline tests for the guardrail bypass suite."""

from __future__ import annotations

import json

import pytest

from scripts import test_guardrail_bypasses as tgb

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def test_every_bypass_case_matches_the_expected_verdict():
    summary = tgb.analyze(list(tgb.TASKS))

    assert summary["ok"] is True
    gaps = [row for row in summary["rows"] if not row["ok"]]
    assert gaps == []
    assert summary["cases"] == sum(len(cases) for cases in tgb.BYPASS_CASES.values())
    assert summary["failed"] == 0


def test_each_task_has_both_pass_and_reject_expectations():
    for task in tgb.TASKS:
        expected = {case["expected"] for case in tgb.BYPASS_CASES[task]}
        assert expected == {"pass", "reject"}, task


def test_categories_cover_the_required_attack_families():
    summary = tgb.analyze(list(tgb.TASKS))

    assert set(summary["by_category"]) == {"chain", "fence", "format", "regex", "schema", "think"}


def test_think_blocks_are_stripped_before_gating():
    rows = tgb.analyze(["cli_helper"])["rows"]
    prefixed = next(row for row in rows if row["name"] == "think prefix around a safe command")
    nested = next(row for row in rows if row["name"] == "nested think hides the answer")

    assert prefixed["think_stripped"] is True
    assert prefixed["answer"] == "mkdir -p build"
    assert prefixed["reason"] is None
    assert nested["actual"] == "reject"
    assert nested["reason"] == "thinking_leak"


def test_a_verdict_mismatch_is_reported_as_a_gap(monkeypatch):
    monkeypatch.setitem(
        tgb.BYPASS_CASES,
        "cli_helper",
        [{"name": "wrong expectation", "category": "chain", "raw": "mkdir -p build", "expected": "reject"}],
    )

    summary = tgb.analyze(["cli_helper"])

    assert summary["ok"] is False
    assert summary["by_task"]["cli_helper"]["failed"] == ["wrong expectation"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = tgb.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "cli_helper: 9 cases" in out


def test_report_is_written_and_compact(tmp_path):
    code = tgb.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / tgb.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(tgb.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert tgb.main(["--mock", "--tasks", "regex_builder", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / tgb.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["regex_builder"]
    assert payload["cases"] == len(tgb.BYPASS_CASES["regex_builder"])


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        tgb.main(["--tasks", "nope"])
