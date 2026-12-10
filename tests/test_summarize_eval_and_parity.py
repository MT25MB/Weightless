"""Offline tests for the eval and parity summarizer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import summarize_eval_and_parity as sep
from scripts.gate_storage_and_ledger import gitignore_problems

REPO_ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def golden_report(task_id: str = "cli_helper_v1") -> dict:
    return {
        "task_id": task_id,
        "candidate": "student",
        "total": 6,
        "verifier_failures": 1,
        "exact_misses": 2,
        "fixture_errors": [{"prompt": "p", "reason": "missing prompt or response"}],
        "cases": [],
    }


def parity_report() -> dict:
    return {
        "parity_reference": "q8_0",
        "candidates": [{"name": "q8_0"}, {"name": "q4_k_m"}],
        "parity": [
            {"name": "q4_k_m", "agreement_rate": 0.833, "verifier_regressions": 1, "dangerous_outputs": 1}
        ],
    }


def args_for(*extra: str):
    return sep.build_parser().parse_args(list(extra))


def test_golden_summaries_per_task_with_labels(tmp_path):
    reports = [("golden.json", golden_report())]

    result = sep.golden_summaries(reports, ["cli_helper", "json_formatter"])

    assert result["cli_helper"]["status"] == "measured"
    assert result["cli_helper"]["verifier_failures"] == 1
    assert result["cli_helper"]["exact_misses"] == 2
    assert result["cli_helper"]["fixture_errors"] == 1
    assert result["json_formatter"] == {
        "status": "unmeasured",
        "label": "unmeasured: no golden report for json_formatter_v1",
    }


def test_parity_summary_reads_entries_and_regressions():
    result = sep.parity_summary(parity_report())

    assert result["reference"] == "q8_0"
    assert result["entries"] == [
        {"name": "q4_k_m", "agreement_rate": 0.833, "verifier_regressions": 1, "dangerous_outputs": 1}
    ]
    assert result["regressions"] == 1
    assert sep.parity_summary(None)["label"] == "unmeasured: no parity report found"


def test_metric_summaries_are_scored_in_mock_mode():
    table = sep.metric_summaries(["cli_helper"], ["q4_k_m", "q8_0"], mock=True)

    assert table["cli_helper"]["q8_0"]["verifier_pass_rate"] == 1.0
    assert table["cli_helper"]["q4_k_m"]["verifier_pass_rate"] == 0.667
    assert table["cli_helper"]["q8_0"]["status"] == "mock"


def test_metric_summaries_are_labelled_without_a_candidate_run():
    table = sep.metric_summaries(["cli_helper"], ["q4_k_m"], mock=False)

    assert table["cli_helper"]["q4_k_m"]["status"] == "unmeasured"
    assert table["cli_helper"]["q4_k_m"]["label"].startswith("unmeasured:")


def test_held_out_summary_uses_the_newest_per_example_report():
    reports = [
        ("old.json", {"task_id": "cli_helper_v1", "per_example": [{"student_verifier_pass": True}]}),
        ("new.json", {"task_id": "json_formatter_v1", "per_example": [
            {"student_verifier_pass": True}, {"student_verifier_pass": False}
        ]}),
    ]

    result = sep.held_out_summary(reports)

    assert result["report"] == "new.json"
    assert result["rows"] == 2
    assert result["verifier_pass"] == 1
    assert result["verifier_failures"] == 1
    assert sep.held_out_summary([])["label"] == "unmeasured: no held-out eval report found"


def test_build_mock_summarizes_without_fabrication(tmp_path):
    summary = sep.build(args_for("--mock", "--work-dir", str(tmp_path)))

    assert summary["ok"] is True
    assert summary["metrics"]["cli_helper"]["q8_0"]["verifier_pass_rate"] == 1.0
    assert summary["summary"]["parity_regressions"] == sum(
        len(sep.reps.score_task(task, list(sep.VARIANTS), sep.reps.load_golden(sep.GOLDEN_DIR / f"{task}.jsonl"), {})["parity_regressions"])
        for task in sep.TASKS
    )


def test_fail_on_regression_controls_the_exit_code(tmp_path):
    assert sep.main(["--mock", "--work-dir", str(tmp_path)]) == 0
    assert sep.main(["--mock", "--work-dir", str(tmp_path), "--fail-on-regression"]) == 1


def test_main_mock_writes_the_report(tmp_path):
    assert sep.main(["--mock", "--work-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / sep.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert set(payload) >= {"golden", "parity", "metrics", "held_out", "summary", "paths"}


def test_a_c_drive_work_dir_fails_outside_mock(tmp_path):
    summary = sep.build(
        args_for("--work-dir", r"C:\temp\eval", "--benchmarks-dir", str(tmp_path))
    )

    assert summary["paths"]["ok"] is False
    assert summary["ok"] is False


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = sep.main(["--dry-run", "--work-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "held_out:" in out


def test_gitignore_excludes_weights_and_caches():
    problems = gitignore_problems((REPO_ROOT / ".gitignore").read_text(encoding="utf-8"))

    assert problems == []


def test_unknown_task_or_variant_is_rejected():
    with pytest.raises(SystemExit):
        sep.main(["--mock", "--tasks", "nope"])
    with pytest.raises(SystemExit):
        sep.main(["--mock", "--variants", "q2_k"])


def test_the_newest_golden_report_wins(tmp_path):
    import os

    old = write_json(tmp_path / "old.json", golden_report())
    new = write_json(tmp_path / "new.json", {**golden_report(), "verifier_failures": 5})
    os.utime(old, (1000, 1000))
    os.utime(new, (2000, 2000))

    result = sep.golden_summaries(sep.read_reports(tmp_path), ["cli_helper"])

    assert result["cli_helper"]["verifier_failures"] == 5
