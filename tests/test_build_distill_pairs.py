"""Offline tests for the distillation pair builder's advisory bucket-share check."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import build_distill_pairs as bd

REPO_ROOT = Path(__file__).resolve().parents[1]
TASK_CONFIG = REPO_ROOT / "configs" / "tasks" / "shell_pipeline.yaml"


def report_with_rows(rows: list[dict]) -> dict:
    return {"task_id": "shell_pipeline_v1", "per_example": rows}


def write_report(path: Path, rows: list[dict]) -> Path:
    path.write_text(json.dumps(report_with_rows(rows)), encoding="utf-8")
    return path


def base_args(path: Path) -> list[str]:
    return ["--report", str(path), "--task-config", str(TASK_CONFIG)]


def test_advisory_bucket_share_warns_but_does_not_fail_by_default(tmp_path, capsys):
    # 3 policy_violation + 3 semantic_miss out of 8 = 37.5% each > 30% advisory,
    # <= 50% hard cap -> exit 0 with advisory warning
    rows = [
        {"prompt": f"policy {i}", "student": "bad", "student_verifier_reason": "blocked_substring:rm -rf /"}
        for i in range(3)
    ] + [
        {"prompt": f"semantic {i}", "student": "bad", "student_verifier_reason": "test_case_failed:10.0.0.5"}
        for i in range(3)
    ] + [
        {"prompt": f"schema {i}", "student": "bad", "student_verifier_reason": "invalid_json"}
        for i in range(2)
    ]
    path = write_report(tmp_path / "report.json", rows)

    assert bd.main(base_args(path)) == 0
    captured = capsys.readouterr()
    assert "advisory: policy_violation share" in captured.err
    assert "advisory: semantic_miss share" in captured.err
    assert "37.5%" in captured.err


def test_advisory_bucket_share_fails_when_strict(tmp_path, capsys):
    # Same data, but --strict-advisory turns the warning into a hard failure
    rows = [
        {"prompt": f"policy {i}", "student": "bad", "student_verifier_reason": "blocked_substring:rm -rf /"}
        for i in range(3)
    ] + [
        {"prompt": f"semantic {i}", "student": "bad", "student_verifier_reason": "test_case_failed:10.0.0.5"}
        for i in range(3)
    ] + [
        {"prompt": f"schema {i}", "student": "bad", "student_verifier_reason": "invalid_json"}
        for i in range(2)
    ]
    path = write_report(tmp_path / "report.json", rows)

    assert bd.main(base_args(path) + ["--strict-advisory"]) == 1
    captured = capsys.readouterr()
    assert "strict-advisory: bucket-share advisory breached" in captured.err


def test_hard_bucket_cap_fails_when_exceeded(tmp_path, capsys):
    # 5 policy_violation out of 8 total = 62.5% > 50% hard cap -> exit 1
    rows = [
        {"prompt": f"policy {i}", "student": "bad", "student_verifier_reason": "blocked_substring:rm -rf /"}
        for i in range(5)
    ] + [
        {"prompt": f"semantic {i}", "student": "bad", "student_verifier_reason": "test_case_failed:10.0.0.5"}
        for i in range(3)
    ]
    path = write_report(tmp_path / "report.json", rows)

    assert bd.main(base_args(path)) == 1
    captured = capsys.readouterr()
    assert "exceeds hard cap" in captured.err


def test_all_bucket_shares_within_threshold_passes(tmp_path, capsys):
    # 1 of each bucket out of 4 total = 25% each < 30% advisory
    rows = [
        {"prompt": "policy one", "student": "bad", "student_verifier_reason": "blocked_substring:rm -rf /"},
        {"prompt": "semantic one", "student": "bad", "student_verifier_reason": "test_case_failed:10.0.0.5"},
        {"prompt": "schema one", "student": "bad", "student_verifier_reason": "invalid_json"},
        {"prompt": "wrapper one", "student": "bad", "student_verifier_reason": "think_leak"},
    ]
    path = write_report(tmp_path / "report.json", rows)

    assert bd.main(base_args(path)) == 0
    captured = capsys.readouterr()
    assert "advisory: all bucket shares within threshold" in captured.out
