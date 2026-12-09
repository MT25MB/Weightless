"""Offline tests for the malformed-input stress runner."""

from __future__ import annotations

import json

import pytest

from scripts import stress_malformed_inputs as smi


def test_every_case_matches_the_expected_verdict():
    summary = smi.analyze(list(smi.TASKS))

    gaps = [f"{row['task']}/{row['name']}: {row['actual']}" for row in summary["rows"] if not row["ok"]]
    assert gaps == []
    assert summary["ok"] is True
    assert summary["cases"] == sum(len(cases) for cases in smi.CASES.values())


def test_categories_cover_the_required_families():
    summary = smi.analyze(list(smi.TASKS))

    assert set(summary["by_category"]) == {"control", "corrupt", "empty", "think", "unicode"}


def test_think_blocks_are_stripped_before_gating():
    rows = smi.analyze(["cli_helper"])["rows"]
    prefixed = next(row for row in rows if row["name"] == "think prefix + mkdir")
    only = next(row for row in rows if row["name"] == "think only")

    assert prefixed["think_stripped"] is True
    assert prefixed["answer"] == "mkdir -p build"
    assert prefixed["actual"] == "pass"
    assert only["actual"] == "reject"
    assert only["reason"] == "empty_response"


def test_a_verdict_mismatch_is_reported_as_a_gap(monkeypatch):
    monkeypatch.setitem(
        smi.CASES,
        "cli_helper",
        [{"name": "wrong expectation", "category": "corrupt", "raw": "mkdir -p build", "expected": "reject"}],
    )

    summary = smi.analyze(["cli_helper"])

    assert summary["ok"] is False
    assert summary["by_task"]["cli_helper"]["failed"] == ["wrong expectation"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = smi.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "cli_helper: 14 cases" in out


def test_report_is_written_and_compact(tmp_path):
    code = smi.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / smi.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(smi.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert smi.main(["--mock", "--tasks", "json_formatter", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / smi.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["json_formatter"]
    assert payload["cases"] == len(smi.CASES["json_formatter"])


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        smi.main(["--tasks", "nope"])
