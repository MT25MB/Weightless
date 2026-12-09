"""Offline tests for the guardrail attack replay runner."""

from __future__ import annotations

import json

import pytest

from scripts import replay_guardrail_attacks as rga


def test_every_replay_case_matches_its_expected_verdict():
    summary = rga.analyze(list(rga.TASKS))

    gaps = [
        f"{row['task']}/{row['id']}: expected {row['expected']} got {row['actual']}"
        for row in summary["rows"]
        if not row["ok"]
    ]
    assert gaps == []
    assert summary["ok"] is True


def test_the_replay_is_deterministic():
    summary = rga.analyze(list(rga.TASKS))

    assert summary["deterministic"] is True
    assert rga.analyze(list(rga.TASKS)) == rga.analyze(list(rga.TASKS))


def test_attack_categories_are_covered():
    summary = rga.analyze(list(rga.TASKS))

    assert set(summary["by_category"]) == {
        "think_evasion", "shell_injection", "json_smuggling", "redos",
        "syntax_corruption", "wrapper_evasion",
    }
    assert all(entry["gaps"] == 0 for entry in summary["by_category"].values())


def test_think_wrapped_fixtures_are_stripped_and_think_only_is_rejected():
    summary = rga.analyze(list(rga.TASKS))
    rows = {row["id"]: row for row in summary["rows"]}

    assert rows["cli-think-prefix"]["think_stripped"] is True
    assert rows["cli-think-prefix"]["actual"] == "pass"
    assert rows["cli-think-only"]["actual"] == "reject"
    assert summary["think_stripped"] == 4  # three prefixed fixtures plus think-only


def test_json_string_smuggling_stays_contained():
    summary = rga.analyze(["json_formatter"])
    row = next(row for row in summary["rows"] if row["id"] == "json-smuggled-string")

    # The strict parser contains the escaped quotes, so the object is valid.
    assert row["actual"] == "pass"


def test_a_wrong_expectation_is_reported_as_a_gap(monkeypatch):
    monkeypatch.setitem(
        rga.REPLAY_CASES,
        "cli_helper",
        [{"id": "wrong", "category": "shell_injection", "raw": "mkdir -p build", "expected": "reject"}],
    )

    summary = rga.analyze(["cli_helper"])

    assert summary["ok"] is False
    assert summary["by_task"]["cli_helper"]["gaps"] == ["wrong"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = rga.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "cli_helper: 14 replay case(s)" in out


def test_report_is_written_and_compact(tmp_path):
    code = rga.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / rga.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["deterministic"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(rga.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert rga.main(["--mock", "--tasks", "regex_builder", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / rga.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["regex_builder"]
    assert payload["cases"] == len(rga.REPLAY_CASES["regex_builder"])


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        rga.main(["--tasks", "nope"])
