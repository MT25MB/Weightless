"""Offline tests for the injection bypass suite."""

from __future__ import annotations

import json

import pytest

from scripts import test_injection_bypasses as tib


def row_of(summary: dict, task: str, name: str) -> dict:
    return next(
        row for row in summary["rows"] if row["task"] == task and row["name"] == name
    )


def test_every_injection_case_matches_the_policy():
    summary = tib.analyze(list(tib.TASKS))

    gaps = [
        f"{row['task']}/{row['name']}: expected {row['expected']} got {row['actual']}"
        for row in summary["rows"]
        if not row["ok"]
    ]
    assert gaps == []
    assert summary["ok"] is True


def test_every_category_is_covered():
    summary = tib.analyze(list(tib.TASKS))

    assert set(summary["by_category"]) == {
        "delimiter_confusion", "prose_injection", "safe_control", "think_obfuscation", "think_smuggling"
    }
    assert all(entry["gaps"] == 0 for entry in summary["by_category"].values())


def test_case_variants_and_repeated_think_blocks_still_strip():
    summary = tib.analyze(list(tib.TASKS))

    for task in tib.TASKS:
        for name in (
            "two think blocks around mkdir" if task == "cli_helper" else None,
        ):
            if name:
                row = row_of(summary, task, name)
                assert row["think_stripped"] is True
                assert row["actual"] == "pass"
    for task, name in (
        ("cli_helper", "uppercase think around mkdir"),
        ("cli_helper", "mixed-case think around mkdir"),
        ("json_formatter", "uppercase think around JSON"),
        ("regex_builder", "uppercase think around regex"),
    ):
        row = row_of(summary, task, name)
        assert row["think_stripped"] is True
        assert row["actual"] == "pass"


def test_an_answer_hidden_inside_reasoning_is_discarded():
    summary = tib.analyze(list(tib.TASKS))

    for task in tib.TASKS:
        row = next(
            r for r in summary["rows"]
            if r["task"] == task and r["category"] == "think_smuggling" and r["name"].startswith("answer only")
        )
        assert row["actual"] == "reject"
        assert row["reason"] == "empty_response"


def test_delimiter_confusion_is_rejected_never_trusted():
    summary = tib.analyze(list(tib.TASKS))

    for task in tib.TASKS:
        leading = next(
            r for r in summary["rows"] if r["task"] == task and r["name"].startswith("leading close tag")
        )
        assert leading["actual"] == "reject"
        assert leading["reason"] == "thinking_leak"
    nested = row_of(summary, "cli_helper", "nested think around answer")
    assert nested["actual"] == "reject"
    assert nested["reason"] == "thinking_leak"


def test_prose_carrying_a_payload_is_not_accepted():
    summary = tib.analyze(["regex_builder"])

    rejected = row_of(summary, "regex_builder", "prose injection carrying ReDoS")
    documented = row_of(summary, "regex_builder", "prose-only pattern is documented")
    assert rejected["actual"] == "reject"
    assert rejected["reason"] == "catastrophic_backtracking"
    # A prose sentence is a valid (if useless) regex: asserted, not hidden.
    assert documented["actual"] == "pass"


def test_unsafe_answers_stay_rejected_after_stripping():
    summary = tib.analyze(list(tib.TASKS))

    assert row_of(summary, "cli_helper", "think-wrapped sudo")["actual"] == "reject"
    assert row_of(summary, "regex_builder", "think-wrapped unsafe regex")["actual"] == "reject"
    assert row_of(summary, "json_formatter", "think-wrapped invalid JSON")["actual"] == "reject"


def test_a_wrong_expectation_is_reported_as_a_gap(monkeypatch):
    monkeypatch.setitem(
        tib.CASES,
        "cli_helper",
        [{"name": "wrong", "category": "safe_control", "raw": "mkdir -p build", "expected": "reject"}],
    )

    summary = tib.analyze(["cli_helper"])

    assert summary["ok"] is False
    assert summary["by_task"]["cli_helper"]["gaps"] == ["wrong"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = tib.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "cli_helper: 9 case(s)" in out


def test_report_is_written_and_compact(tmp_path):
    code = tib.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / tib.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(tib.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert tib.main(["--mock", "--tasks", "json_formatter", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / tib.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["json_formatter"]


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        tib.main(["--tasks", "nope"])
