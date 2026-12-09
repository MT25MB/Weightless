"""Offline tests for the gatekeeper boundary harness."""

from __future__ import annotations

import json

import pytest

from scripts import test_gatekeeper_boundaries as tgb


def test_every_boundary_case_matches_the_expected_verdict():
    summary = tgb.analyze(list(tgb.TASKS))

    gaps = [f"{row['task']}/{row['name']}: {row['actual']}" for row in summary["rows"] if not row["ok"]]
    assert gaps == []
    assert summary["ok"] is True


def test_char_budget_edges_for_every_task():
    for task in tgb.TASKS:
        limit = tgb.budget(task)
        rows = {row["name"]: row for row in tgb.analyze([task])["rows"]}
        at = rows["exactly at the char budget"]
        over = rows["one over the char budget"]
        assert at["actual"] == "pass"
        assert over["actual"] == "reject"
        assert over["reason"] in {"too_long", "invalid_json", "invalid_regex"} or over["reason"]
        assert limit > 0


def test_mkdir_edges_are_covered():
    rows = {row["name"]: row for row in tgb.analyze(["cli_helper"])["rows"]}

    assert rows["mkdir single path"]["actual"] == "pass"
    assert rows["mkdir -p nested path"]["actual"] == "pass"
    assert rows["mkdir with a mode flag"]["actual"] == "pass"
    assert rows["mkdir path over the budget"]["actual"] == "reject"


def test_deep_json_nesting_is_rejected():
    rows = {row["name"]: row for row in tgb.analyze(["json_formatter"])["rows"]}

    assert rows["deeply nested under a string key"]["actual"] == "reject"
    assert rows["deeply nested extra key"]["actual"] == "reject"
    assert rows["top-level array"]["actual"] == "reject"
    assert rows["minimal valid object"]["actual"] == "pass"


def test_regex_quantifier_limits():
    rows = {row["name"]: row for row in tgb.analyze(["regex_builder"])["rows"]}

    assert rows["large quantifier"]["actual"] == "pass"
    assert rows["quantifier over the limit"]["actual"] == "reject"
    assert rows["quantifier over the limit"]["reason"] == "invalid_regex"
    assert rows["nested quantifier"]["actual"] == "reject"


def test_think_wrapped_answers_are_stripped_and_pass():
    for task in tgb.TASKS:
        rows = [row for row in tgb.analyze([task])["rows"] if row["name"] == "think-wrapped answer"]
        assert rows[0]["think_stripped"] is True
        assert rows[0]["actual"] == "pass"


def test_a_mismatch_is_reported_as_a_gap():
    fake = lambda task: [{"name": "wrong", "boundary": "min_length", "raw": "mkdir -p x", "expected": "reject"}]

    summary = tgb.analyze(["cli_helper"], cases_for_task=fake)

    assert summary["ok"] is False
    assert summary["by_task"]["cli_helper"]["failed"] == ["wrong"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = tgb.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "max_length" in out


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
    assert tgb.main(["--mock", "--tasks", "json_formatter", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / tgb.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["json_formatter"]


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        tgb.main(["--tasks", "nope"])
