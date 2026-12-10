"""Offline tests for the context saturation tester."""

from __future__ import annotations

import json

import pytest

from scripts import test_context_saturation as tcs


def tiers_of(fractions=(0.25, 0.5, 1.0, 1.1)) -> list[dict]:
    return tcs.tier_budgets(2048, fractions)


def row_of(summary: dict, task: str, fraction: float) -> dict:
    return next(
        row for row in summary["rows"] if row["task"] == task and row["fraction"] == fraction
    )


def test_tiers_scale_with_the_target():
    tiers = tcs.tier_budgets(1000, (0.25, 1.0, 1.1))

    assert [tier["tokens"] for tier in tiers] == [250, 1000, 1100]


def test_prompt_tokens_track_the_requested_fill():
    prompt = tcs.build_prompt("cli_helper", 200)

    assert prompt.startswith("Context: ")
    assert tcs.estimate_text(prompt) >= 200


def test_gates_and_stripping_hold_at_every_tier():
    summary = tcs.analyze(list(tcs.TASKS), 2048, (0.25, 0.5, 0.9, 1.0, 1.1))

    assert summary["ok"] is True
    for row in summary["rows"]:
        assert row["gate_passed"] is True, row
        assert row["stripped_intact"] is True, row
        assert row["gate_reason"] is None


def test_headroom_shrinks_and_turns_negative_past_the_target():
    summary = tcs.analyze(["cli_helper"], 2048, (0.25, 1.0, 1.1))

    small = row_of(summary, "cli_helper", 0.25)
    full = row_of(summary, "cli_helper", 1.0)
    over = row_of(summary, "cli_helper", 1.1)

    assert small["fits_context"] is True
    assert small["headroom"] > full["headroom"]
    assert over["fits_context"] is False
    assert over["exceeds_context"] is True
    assert over["headroom"] < 0
    assert over["label"].startswith("unmeasured:")
    # At 100% fill the prompt alone leaves no room for the answer.
    assert summary["by_task"]["cli_helper"]["first_exceeding_fraction"] == 1.0


def test_exceeding_rows_are_counted_but_do_not_fail_the_run():
    summary = tcs.analyze(["json_formatter"], 2048, (0.5, 2.0))

    assert summary["by_task"]["json_formatter"]["exceeding"] == 1
    assert summary["ok"] is True


def test_report_is_compact_and_never_stores_the_prompt(tmp_path):
    code = tcs.main(["--mock", "--target-tokens", "400", "--output-dir", str(tmp_path)])

    assert code == 0
    path = tmp_path / tcs.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["target_tokens"] == 400
    assert payload["summary"]["rows"] == len(tcs.TASKS) * len(tcs.DEFAULT_TIER_FRACTIONS)
    assert all("Context: " not in json.dumps(row) for row in payload["rows"])
    assert path.stat().st_size < 50_000


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = tcs.main(["--dry-run", "--target-tokens", "2048", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "tier  1.0: fill=2048 tokens" in out


def test_task_subset(tmp_path):
    assert tcs.main(["--mock", "--tasks", "regex_builder", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / tcs.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["by_task"]) == ["regex_builder"]


def test_invalid_target_tiers_and_tasks_are_rejected():
    with pytest.raises(SystemExit):
        tcs.main(["--target-tokens", "0"])
    with pytest.raises(SystemExit):
        tcs.main(["--tiers", "0.5,0"])
    with pytest.raises(SystemExit):
        tcs.main(["--tasks", "nope"])
