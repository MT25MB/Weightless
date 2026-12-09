"""Offline tests for the seed stability and variance runner."""

from __future__ import annotations

import json

import pytest

from scripts import check_seed_stability as css
from scripts import fuzz_prompts as fz

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def test_spread_reports_mean_stdev_and_range():
    result = css.spread([1.0, 0.5, 0.5])

    assert result["count"] == 3
    assert result["mean"] == 0.667
    assert result["min"] == 0.5
    assert result["max"] == 1.0
    assert result["spread"] == 0.5
    assert result["stdev"] == 0.236
    assert css.spread([])["count"] == 0


def test_analysis_is_deterministic():
    first = css.run_analysis([1, 2], list(css.TASKS), 3)
    second = css.run_analysis([1, 2], list(css.TASKS), 3)

    assert first == second


def test_analysis_covers_every_seed_and_task():
    report = css.run_analysis([1, 2], ["cli_helper", "regex_builder"], 2)

    assert len(report["rows"]) == 2 * 2
    assert {(row["seed"], row["task"]) for row in report["rows"]} == {
        (1, "cli_helper"), (1, "regex_builder"), (2, "cli_helper"), (2, "regex_builder")
    }
    assert report["per_task"]["cli_helper"]["pass_rate"]["count"] == 2


def test_think_wrapping_measures_stripping_without_flipping():
    verdict = css.evaluate_case("cli_helper", "mkdir -p build")

    assert verdict["plain_passed"] is True
    assert verdict["think_changed"] is True
    assert verdict["stripped_intact"] is True
    verdicts = [css.evaluate_case("cli_helper", case["response"]) for case in fz.build_cases("cli_helper", count=3)]
    assert any(item["think_changed"] for item in verdicts)


def test_a_verdict_flip_is_detected():
    verdict = css.evaluate_case("cli_helper", THINK_OPEN + "mkdir -p build")

    assert verdict["plain_reason"] == "thinking_leak"
    assert verdict["verdict_flipped"] is True


def test_split_checks_have_no_overlap():
    for seed in (1, 2, 3):
        split = css.split_check(seed, list(css.TASKS), 3)

        assert split["ok"] is True
        assert split["leaked"] == {}
        assert split["sizes"]["train"] >= split["sizes"]["val"] >= split["sizes"]["eval"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = css.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "seeds:" in out


def test_reports_are_written_as_json_and_markdown(tmp_path):
    code = css.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    payload = json.loads((tmp_path / css.JSON_NAME).read_text(encoding="utf-8"))
    markdown = (tmp_path / css.MD_NAME).read_text(encoding="utf-8")
    assert payload["mock"] is True
    assert payload["seeds"] == list(css.MOCK_SEEDS)
    assert len(payload["rows"]) == len(css.MOCK_SEEDS) * len(css.TASKS)
    assert "| Task | Pass rate mean |" in markdown
    assert "## Split non-overlap" in markdown
    assert (tmp_path / css.JSON_NAME).stat().st_size < 50_000


def test_mock_uses_small_defaults_but_explicit_seeds_win(tmp_path):
    assert css.main(["--mock", "--output-dir", str(tmp_path)]) == 0
    payload = json.loads((tmp_path / css.JSON_NAME).read_text(encoding="utf-8"))
    assert payload["seeds"] == list(css.MOCK_SEEDS)
    assert payload["count"] == css.MOCK_COUNT

    assert css.main(["--mock", "--seeds", "7,9", "--count", "2", "--output-dir", str(tmp_path)]) == 0
    payload = json.loads((tmp_path / css.JSON_NAME).read_text(encoding="utf-8"))
    assert payload["seeds"] == [7, 9]
    assert payload["count"] == 2


def test_invalid_seeds_count_and_tasks_are_rejected():
    with pytest.raises(SystemExit):
        css.main(["--mock", "--seeds", "a,b"])
    with pytest.raises(SystemExit):
        css.main(["--mock", "--seeds", ""])
    with pytest.raises(SystemExit):
        css.main(["--mock", "--count", "-1"])
    with pytest.raises(SystemExit):
        css.main(["--mock", "--tasks", "nope"])
