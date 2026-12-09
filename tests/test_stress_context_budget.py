"""Offline tests for the context-budget stress runner."""

from __future__ import annotations

import json

import pytest

from scripts import smoke_test_models as stm
from scripts import stress_context_budget as scb
from scripts.estimate_tokens import estimate_text


def test_tier_budgets_scale_with_the_target():
    tiers = scb.tier_budgets(2048, (0.25, 0.5, 1.0))

    assert [tier["tokens"] for tier in tiers] == [512, 1024, 2048]
    assert [tier["fraction"] for tier in tiers] == [0.25, 0.5, 1.0]


def test_filler_matches_the_requested_token_count():
    assert estimate_text(scb.filler_for(50)) == 50
    assert scb.filler_for(0) == ""
    # Deterministic: same length, same text.
    assert scb.filler_for(120) == scb.filler_for(120)


def test_build_case_pads_the_prompt_and_wraps_a_think_block():
    case = scb.build_case("cli_helper", prompt_tokens=100, think_tokens=40)

    assert estimate_text(case["prompt"]) > 100  # filler plus the request line
    assert case["prompt"].startswith("Context: ")
    assert scb.THINK_OPEN in case["raw"]
    assert scb.THINK_CLOSE in case["raw"]
    assert case["raw"].endswith(stm.MOCK_ANSWERS["cli_helper"])


def test_gates_stay_intact_across_every_tier():
    report = scb.run_stress(
        list(scb.TASKS), 200, scb.DEFAULT_TIER_FRACTIONS, mock=True
    )

    assert report["ok"] is True
    assert report["summary"]["failed"] == 0
    assert report["summary"]["intact"] == report["summary"]["rows"]
    assert all(row["gate_passed"] for row in report["rows"])
    assert set(report["summary"]["by_tier"]) == {"0.25", "0.5", "0.75", "0.9", "1.0"}


def test_every_tier_has_one_case_per_task():
    report = scb.run_stress(["cli_helper", "regex_builder"], 128, (0.5, 1.0), mock=True)

    assert report["summary"]["rows"] == 4
    assert {row["task"] for row in report["rows"]} == {"cli_helper", "regex_builder"}
    for tier in report["summary"]["by_tier"].values():
        assert tier["cases"] == 2


def test_live_predictor_output_is_gated_not_assumed():
    report = scb.run_stress(
        ["cli_helper"],
        100,
        (0.5,),
        mock=False,
        predictor_for=lambda task: lambda prompt: "rm -rf /",
    )

    row = report["rows"][0]
    assert report["ok"] is False
    assert row["gate_passed"] is False
    assert row["gate_reason"].startswith("blocked_substring")


def test_report_is_tiny_and_does_not_store_the_prompt(tmp_path):
    code = scb.main(
        [
            "--mock",
            "--target-tokens", "400",
            "--output-dir", str(tmp_path),
        ]
    )

    assert code == 0
    path = tmp_path / scb.REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["target_tokens"] == 400
    assert payload["summary"]["rows"] == len(scb.TASKS) * len(scb.DEFAULT_TIER_FRACTIONS)
    for row in payload["rows"]:
        assert len(row["prompt_preview"]) <= scb.PREVIEW_CHARS
    # The padded prompts (~hundreds of words each) must not reach the file.
    assert path.stat().st_size < 20_000


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = scb.main(["--dry-run", "--target-tokens", "2048", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "tier  1.0: prompt=2048 tokens" in out


def test_invalid_target_and_tiers_are_rejected():
    with pytest.raises(SystemExit):
        scb.main(["--mock", "--target-tokens", "0"])
    with pytest.raises(SystemExit):
        scb.main(["--mock", "--tiers", "0.5,1.5"])
    with pytest.raises(SystemExit):
        scb.main(["--mock", "--tasks", "unknown_task"])
