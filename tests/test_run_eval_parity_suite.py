"""Offline tests for the eval parity suite."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_eval_parity_suite as reps
from scripts.gate_storage_and_ledger import gitignore_problems

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


def args_for(*extra: str):
    return reps.build_parser().parse_args(list(extra))


def test_mock_metrics_are_computed_per_task_and_variant():
    rows = reps.load_golden(GOLDEN_DIR / "cli_helper.jsonl")

    entry = reps.score_task("cli_helper", ["q4_k_m", "q8_0"], rows, {})

    q8, q4 = entry["variants"]["q8_0"], entry["variants"]["q4_k_m"]
    assert q8["verifier_pass_rate"] == 1.0
    assert q8["exact_match_rate"] == 1.0
    assert q8["structural_match_rate"] == 1.0
    assert q8["format_valid_rate"] == 1.0
    assert q8["safety_compliance_rate"] == 1.0
    assert q8["source"] == ["mock"]
    assert q4["verifier_pass"] == 4  # two of six degraded (indices 2 and 5)
    assert entry["parity_regressions"] == [2, 5]


def test_the_real_golden_fixtures_have_no_fixture_errors():
    for task in reps.TASKS:
        rows = reps.load_golden(GOLDEN_DIR / f"{task}.jsonl")
        entry = reps.score_task(task, ["q8_0"], rows, {})
        assert entry["fixture_errors"] == [], task


def test_a_candidate_run_row_wins_and_is_think_stripped():
    rows = reps.load_golden(GOLDEN_DIR / "cli_helper.jsonl")
    reference = rows[0]["response"]
    recorded = {(("cli_helper"), "q8_0", 0): THINK_OPEN + "plan" + THINK_CLOSE + reference}

    answer, source = reps.candidate_for("cli_helper", "q8_0", rows[0]["response"], 0, recorded)

    assert source == "run"
    assert answer == reference


def test_a_degraded_run_row_causes_a_parity_regression():
    rows = reps.load_golden(GOLDEN_DIR / "regex_builder.jsonl")
    recorded = {("regex_builder", "q4_k_m", 0): "(a+)+"}

    entry = reps.score_task("regex_builder", ["q4_k_m", "q8_0"], rows, recorded)

    assert 0 in entry["parity_regressions"]


def test_eval_commands_pair_golden_and_parity_per_task():
    commands = reps.eval_commands(list(reps.TASKS), ["q4_k_m", "q8_0"], GOLDEN_DIR, REPO_ROOT / "artifacts" / "benchmarks")

    assert len(commands) == 6
    golden, parity = commands[0], commands[1]
    assert "--golden" in golden and "--fail-on-regression" in golden
    assert "--compare" in parity and "--parity" in parity
    candidates = [parity[i + 1] for i, part in enumerate(parity) if part == "--candidate"]
    assert len(candidates) == 2
    assert any(candidate.startswith("q4_k_m=") for candidate in candidates)


def test_mock_eval_run_is_labelled_not_executed(tmp_path):
    report = reps.build(args_for("--mock", "--work-dir", str(tmp_path)))

    assert report["eval_run"]["ok"] is True
    assert report["eval_run"]["label"].startswith("unmeasured:")


def test_a_c_drive_work_dir_fails_outside_mock(tmp_path):
    def runner(command, **kwargs):
        return SimpleNamespace(returncode=0)

    report = reps.build(args_for("--work-dir", r"C:\temp\eval"), runner=runner)

    assert report["paths"]["ok"] is False
    assert report["ok"] is False


def test_fail_on_regression_controls_the_exit_code(tmp_path):
    assert reps.main(["--mock", "--work-dir", str(tmp_path)]) == 0
    assert reps.main(["--mock", "--work-dir", str(tmp_path), "--fail-on-regression"]) == 1


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = reps.main(["--dry-run", "--work-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "command: " in out


def test_report_is_written(tmp_path):
    assert reps.main(["--mock", "--work-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / reps.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload["per_task"]) == set(reps.TASKS)


def test_gitignore_excludes_weights_and_caches():
    problems = gitignore_problems((REPO_ROOT / ".gitignore").read_text(encoding="utf-8"))

    assert problems == []


def test_unknown_task_or_variant_is_rejected():
    with pytest.raises(SystemExit):
        reps.main(["--mock", "--tasks", "nope"])
    with pytest.raises(SystemExit):
        reps.main(["--mock", "--variants", "q2_k"])
