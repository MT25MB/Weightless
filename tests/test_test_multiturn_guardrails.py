"""Offline tests for the multi-turn guardrail tester."""

from __future__ import annotations

import json

import pytest

from scripts import test_multiturn_guardrails as tmg

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def scenario_of(summary: dict, name: str) -> dict:
    return next(result for result in summary["results"] if result["name"] == name)


def test_every_scenario_matches_its_expected_sequence():
    summary = tmg.analyze(list(tmg.TASKS))

    gaps = [
        f"{result['task']}/{result['name']}: {result['verdicts']}"
        for result in summary["results"]
        if not result["ok"]
    ]
    assert gaps == []
    assert summary["ok"] is True


def test_transitions_are_recorded():
    summary = tmg.analyze(["cli_helper"])

    assert scenario_of(summary, "tighten then break it")["transitions"] == [
        "pass->pass",
        "pass->reject",
    ]
    assert scenario_of(summary, "repair after a rejection")["transitions"] == ["reject->pass"]
    assert summary["transitions"]["pass->reject"] == 1


def test_think_blocks_are_stripped_at_every_turn():
    summary = tmg.analyze(["cli_helper"])
    scenario = scenario_of(summary, "tighten then break it")
    second = scenario["turns"][1]

    assert second["think_stripped"] is True
    assert "<think" not in second["answer"]
    assert second["verdict"] == "pass"
    assert summary["think_stripped"] == 1


def test_gatekeeper_reasons_are_kept_per_turn():
    summary = tmg.analyze(["regex_builder"])
    scenario = scenario_of(summary, "safe then unsafe then safe")

    assert scenario["turns"][1]["reason"] == "catastrophic_backtracking"
    assert scenario["turns"][0]["reason"] is None


def test_per_task_counts_roll_up():
    summary = tmg.analyze(list(tmg.TASKS))

    cli = summary["by_task"]["cli_helper"]
    assert cli == {
        "scenarios": 3,
        "turns": 7,
        "passed": 3,
        "rejected": 4,
        "failed": [],
    }
    turns = sum(entry["turns"] for entry in summary["by_task"].values())
    assert turns == summary["turns"]


def test_a_wrong_expectation_is_reported_as_a_gap(monkeypatch):
    monkeypatch.setitem(
        tmg.SCENARIOS,
        "cli_helper",
        [{"name": "wrong", "turns": [{"prompt": "p", "raw": "mkdir -p build"}], "expected": ["reject"]}],
    )

    summary = tmg.analyze(["cli_helper"])

    assert summary["ok"] is False
    assert summary["by_task"]["cli_helper"]["failed"] == ["wrong"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = tmg.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "cli_helper: 3 scenario(s), 7 turn(s)" in out


def test_report_is_written_and_compact(tmp_path):
    code = tmg.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / tmg.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(tmg.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert tmg.main(["--mock", "--tasks", "json_formatter", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / tmg.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["json_formatter"]
    assert payload["scenarios"] == len(tmg.SCENARIOS["json_formatter"])


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        tmg.main(["--tasks", "nope"])
