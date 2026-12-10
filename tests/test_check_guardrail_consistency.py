"""Offline tests for the cross-task guardrail consistency checker."""

from __future__ import annotations

import json

import pytest

from scripts import check_guardrail_consistency as cgc


def prop_of(summary: dict, name: str) -> dict:
    return next(row for row in summary["properties"] if row["property"] == name)


def test_every_shared_property_is_consistent_and_expected():
    summary = cgc.analyze(list(cgc.TASKS))

    assert summary["ok"] is True
    assert summary["problems"] == []
    for row in summary["properties"]:
        assert row["consistent"] is True, row
        assert row["matches_expected"] is True, row


def test_think_wrapped_answers_pass_for_every_task():
    entry = prop_of(cgc.analyze(list(cgc.TASKS)), "think-wrapped")

    assert set(entry["verdicts"].values()) == {"pass"}


def test_multi_line_answers_reject_for_every_task():
    entry = prop_of(cgc.analyze(list(cgc.TASKS)), "multi-line")

    assert set(entry["verdicts"].values()) == {"reject"}


def test_a_divergent_task_is_detected(monkeypatch):
    properties = [
        {
            "name": "divergent",
            "build": lambda task: cgc.VALID[task] if task == "cli_helper" else "not valid",
            "expected": "pass",
        }
    ]

    summary = cgc.analyze(list(cgc.TASKS), properties)

    assert summary["ok"] is False
    assert summary["properties"][0]["consistent"] is False
    assert "tasks disagree" in summary["problems"][0]


def test_a_consistent_but_wrong_expectation_is_detected(monkeypatch):
    properties = [{"name": "wrong", "build": lambda task: cgc.VALID[task], "expected": "reject"}]

    summary = cgc.analyze(list(cgc.TASKS), properties)

    assert summary["ok"] is False
    assert "expected reject" in summary["problems"][0]


def test_a_task_subset_still_matches_expectations():
    summary = cgc.analyze(["cli_helper"])

    assert summary["ok"] is True
    assert set(prop_of(summary, "plain valid")["verdicts"]) == {"cli_helper"}


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = cgc.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written_and_compact(tmp_path):
    assert cgc.main(["--mock", "--output-dir", str(tmp_path)]) == 0

    path = tmp_path / cgc.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert len(payload["properties"]) == len(cgc.PROPERTIES)
    assert path.stat().st_size < 50_000


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        cgc.main(["--tasks", "nope"])
