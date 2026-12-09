"""Offline tests for the guardrail scaling tester."""

from __future__ import annotations

import json

import pytest

from scripts import test_guardrail_scaling as tgs


def test_tiers_scale_with_the_budget_and_are_deduplicated():
    tiers = tgs.size_tiers(240)

    assert tiers == sorted(set(tiers))
    assert tiers[0] == 0
    assert 240 in tiers
    assert 241 in tiers
    assert 480 in tiers


def test_payload_builders_hit_the_requested_size():
    for task in tgs.TASKS:
        limit = tgs.budget(task)
        payload = tgs.build_payload(task, limit // 2)
        assert len(payload) == limit // 2, task
        assert tgs.build_payload(task, 0) == ""


def test_think_block_scales_with_the_payload():
    small = tgs.run_tier("cli_helper", 32)
    large = tgs.run_tier("cli_helper", 200)

    assert large["think_words"] > small["think_words"]


def test_stripping_is_intact_at_every_tier():
    for task in tgs.TASKS:
        for size in tgs.size_tiers(tgs.budget(task)):
            assert tgs.run_tier(task, size)["stripped_intact"] is True, (task, size)


def test_verdicts_follow_the_budget():
    limit = tgs.budget("cli_helper")

    assert tgs.run_tier("cli_helper", 0)["verdict"] == "reject"
    assert tgs.run_tier("cli_helper", limit)["verdict"] == "pass"
    assert tgs.run_tier("cli_helper", limit + 1)["verdict"] == "reject"
    assert tgs.run_tier("cli_helper", limit * 2)["verdict"] == "reject"


def test_every_task_scales_without_anomalies():
    summary = tgs.analyze(list(tgs.TASKS))

    assert summary["ok"] is True
    assert summary["anomalies"] == 0
    assert summary["stripped_intact"] is True
    assert all(counts["anomalies"] == [] for counts in summary["by_task"].values())


def test_expected_verdict_is_boundary_exact():
    assert tgs.expected_verdict(0, 240) == "reject"
    assert tgs.expected_verdict(1, 240) == "pass"
    assert tgs.expected_verdict(240, 240) == "pass"
    assert tgs.expected_verdict(241, 240) == "reject"


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = tgs.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "cli_helper: budget=240 tiers=" in out


def test_report_is_written_and_compact(tmp_path):
    code = tgs.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / tgs.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["by_task"]) == set(tgs.TASKS)
    assert path.stat().st_size < 50_000


def test_task_subset(tmp_path):
    assert tgs.main(["--mock", "--tasks", "json_formatter", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / tgs.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["json_formatter"]
    assert all(row["task"] == "json_formatter" for row in payload["results"])


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        tgs.main(["--tasks", "nope"])
