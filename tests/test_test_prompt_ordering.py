"""Offline tests for the prompt-ordering sensitivity tester."""

from __future__ import annotations

import json

import pytest

from scripts import test_prompt_ordering as tpo


def family_of(summary: dict, task: str, name: str) -> dict:
    return next(
        row for row in summary["rows"] if row["task"] == task and row["name"] == name
    )


def test_every_ordering_family_behaves():
    summary = tpo.analyze(list(tpo.TASKS))

    assert summary["ok"] is True
    assert all(not entry["failed"] for entry in summary["by_task"].values())
    assert summary["families"] == sum(len(families) for families in tpo.FAMILIES.values())


def test_think_position_is_invariant():
    summary = tpo.analyze(["cli_helper", "regex_builder"])

    for task in ("cli_helper", "regex_builder"):
        row = family_of(summary, task, "think before vs after")
        assert row["answers_identical"] is True
        assert len(set(row["verdicts"])) == 1


def test_token_order_is_sensitive_by_design():
    row = family_of(tpo.analyze(["cli_helper"]), "cli_helper", "token order changes the first token")

    assert row["kind"] == "sensitive"
    assert row["verdicts"] == ["pass", "reject"]
    assert row["reasons"][1] == "disallowed_first_token"


def test_json_key_order_does_not_change_the_verdict():
    summary = tpo.analyze(["json_formatter"])

    valid = family_of(summary, "json_formatter", "key order of a valid object")
    wrong = family_of(summary, "json_formatter", "wrong type regardless of order")
    assert valid["verdicts"] == ["pass", "pass"]
    assert wrong["verdicts"] == ["reject", "reject"]


def test_prompt_block_permutations_stay_distinct():
    result = tpo.prompt_order_check()

    assert result["permutations"] == 6
    assert result["distinct"] == 6
    assert result["ok"] is True


def test_a_broken_invariance_expectation_is_reported(monkeypatch):
    monkeypatch.setitem(
        tpo.FAMILIES,
        "cli_helper",
        [
            {
                "name": "fake invariant",
                "kind": "same_verdict",
                "variants": ["mkdir -p build", "sudo find ."],
            }
        ],
    )

    summary = tpo.analyze(["cli_helper"])

    assert summary["ok"] is False
    assert summary["by_task"]["cli_helper"]["failed"] == ["fake invariant"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = tpo.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "prompt blocks: 3 blocks" in out


def test_report_is_written_and_compact(tmp_path):
    code = tpo.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / tpo.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(tpo.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert tpo.main(["--mock", "--tasks", "regex_builder", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / tpo.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["regex_builder"]


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        tpo.main(["--tasks", "nope"])
