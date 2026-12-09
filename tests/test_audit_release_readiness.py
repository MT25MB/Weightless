"""Offline tests for the release readiness audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import audit_release_readiness as arr


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant, name in (("q8_0", "student.q8_0.gguf"), ("q4_k_m", "student.q4_k_m.gguf")):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / name).write_bytes(f"fake-{quant}".encode())
    return root


def test_evaluations_are_calibrated_both_ways():
    result = arr.check_evaluations(list(arr.TASKS))

    assert result["ok"] is True, result["problems"]
    assert result["cases"] == sum(len(cases) for cases in arr.EVAL_CASES.values())
    assert any(row["expected_pass"] for row in result["rows"])
    assert any(not row["expected_pass"] for row in result["rows"])


def test_a_miscalibrated_expectation_is_caught(monkeypatch):
    monkeypatch.setitem(arr.EVAL_CASES, "cli_helper", [("mkdir -p build", False)])

    result = arr.check_evaluations(["cli_helper"])

    assert result["ok"] is False
    assert result["problems"][0].startswith("cli_helper: expected reject")


def test_think_blocks_are_stripped_in_the_evaluation():
    rows = arr.check_evaluations(["cli_helper"])["rows"]
    think_row = next(row for row in rows if row["answer"] == "mkdir -p build")

    assert think_row["gate_passed"] is True


def test_artifacts_verified_with_real_checksums(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    result = arr.check_artifacts(model_dir, ["Q8_0"], ["cli_helper"], mock=False)

    assert result["ok"] is True
    entry = result["artifacts"]["cli_helper:Q8_0"]
    assert entry["status"] == "verified"
    assert entry["sha256"] == hashlib.sha256(b"fake-q8_0").hexdigest()


def test_missing_artifacts_fail_with_labels(tmp_path):
    result = arr.check_artifacts(tmp_path / "missing", ["Q8_0"], ["cli_helper"], mock=False)

    assert result["ok"] is False
    assert result["artifacts"]["cli_helper:Q8_0"]["label"].startswith("unmeasured:")


def test_mock_artifacts_are_labelled_not_verified(tmp_path):
    result = arr.check_artifacts(tmp_path / "missing", ["Q8_0"], ["cli_helper"], mock=True)

    assert result["ok"] is True
    assert result["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"
    assert result["artifacts"]["cli_helper:Q8_0"]["label"].startswith("unmeasured:")


def test_gates_are_filtered_to_requested_tasks():
    result = arr.check_task_gates(["regex_builder"])

    assert result["ok"] is True
    assert result["cases"] == 3
    assert {row["task"] for row in result["results"]} == {"regex_builder"}


def test_benchmark_placeholder_numbers_fail_the_audit(tmp_path):
    site = tmp_path / "benchmarks.json"
    site.write_text(
        json.dumps(
            {
                "tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5.0}],
                "candidates": [],
            }
        ),
        encoding="utf-8",
    )

    result = arr.check_benchmarks(tmp_path / "none", site, mock=False)

    assert result["ok"] is False
    assert any("unmeasured but has p95_latency_ms" in problem for problem in result["problems"])


def test_real_site_payload_is_honest():
    result = arr.check_benchmarks(arr.DEFAULT_BENCHMARKS_DIR, arr.DEFAULT_SITE_DATA, mock=False)

    assert result["ok"] is True, result["problems"]


def test_mock_mode_needs_no_files(capsys):
    assert arr.main(["--mock"]) == 0

    assert "release ready" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path, capsys):
    report = tmp_path / "readiness.json"

    code = arr.main(["--mock", "--dry-run", "--out-json", str(report)])

    assert code == 0
    assert not report.exists()
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "evaluations:" in out


def test_out_json_is_written(tmp_path):
    report = tmp_path / "readiness.json"

    assert arr.main(["--mock", "--out-json", str(report)]) == 0

    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert set(payload["checks"]) == {"artifacts", "gates", "evaluations", "benchmarks"}


def test_main_fails_without_artifacts(tmp_path, capsys):
    code = arr.main(["--model-dir", str(tmp_path / "missing")])

    assert code == 1
    assert "release NOT ready" in capsys.readouterr().out


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        arr.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        arr.main(["--mock", "--tasks", "nope"])
