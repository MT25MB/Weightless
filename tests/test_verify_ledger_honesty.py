"""Offline tests for the ledger honesty verifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import verify_ledger_honesty as vlh


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant in ("q8_0", "q4_k_m"):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / f"student.{quant}.gguf").write_bytes(f"fake-{quant}".encode())
    return root


def clean_row() -> dict:
    return {
        "tier": "tier0_local_rig",
        "passed": True,
        "gates": {"latency": True, "accuracy": True},
        "p95_latency_ms": 776.55,
        "mean_latency_ms": 500.0,
        "tokens_per_second": 58.6,
        "peak_rss_bytes": 206 * 1024**2,
        "artifact_bytes": 397807584,
        "format_valid_rate": 1.0,
        "verifier_pass_rate": 0.9,
        "verifier_pass": 9,
        "total": 10,
    }


def clean_report() -> dict:
    return {"mock": False, "model_path": "student-q4_k_m.gguf", "tiers": [clean_row()]}


def test_a_clean_report_has_no_findings():
    assert vlh.record_problems("r.json", clean_report()) == []


def test_gate_mismatch_is_flagged():
    report = clean_report()
    report["tiers"][0]["gates"]["accuracy"] = False

    problems = vlh.record_problems("r.json", report)

    assert problems == ["r.json: tier0_local_rig passed=True but its gates say False"]


def test_rates_outside_the_unit_interval_are_flagged():
    report = clean_report()
    report["tiers"][0]["verifier_pass_rate"] = 1.5
    report["tiers"][0]["format_valid_rate"] = -0.1

    problems = vlh.record_problems("r.json", report)

    assert any("verifier_pass_rate=1.5" in problem for problem in problems)
    assert any("format_valid_rate=-0.1" in problem for problem in problems)


def test_p95_below_mean_is_flagged():
    report = clean_report()
    report["tiers"][0]["p95_latency_ms"] = 100.0
    report["tiers"][0]["mean_latency_ms"] = 200.0

    problems = vlh.record_problems("r.json", report)

    assert problems == ["r.json: tier0_local_rig p95=100.0 is below mean=200.0"]


def test_counts_over_total_are_flagged():
    report = clean_report()
    report["tiers"][0]["verifier_pass"] = 11

    problems = vlh.record_problems("r.json", report)

    assert problems == ["r.json: tier0_local_rig verifier_pass=11 exceeds total=10"]


def test_gguf_file_sums_must_match_the_recorded_total():
    report = clean_report()
    report["candidates"] = [
        {
            "name": "q4_k_m",
            "gguf_files": [{"bytes": 10}, {"bytes": 20}],
            "gguf_total_bytes": 40,
        }
    ]

    problems = vlh.record_problems("r.json", report)

    assert problems == ["r.json: q4_k_m gguf files sum to 30 but total is 40"]


def test_unmeasured_rows_with_numbers_are_flagged():
    report = clean_report()
    report["tiers"].append({"tier": "t1", "measured": False, "p95_latency_ms": 5.0})

    problems = vlh.record_problems("r.json", report)

    assert "r.json: t1 unmeasured but has p95_latency_ms" in problems


def test_a_missing_label_is_a_warning():
    report = clean_report()
    del report["mock"]

    assert vlh.record_problems("r.json", report) == []
    assert vlh.record_warnings("r.json", report) == ["r.json: missing explicit mock/measured label"]
    assert vlh.record_warnings("r.json", clean_report()) == []


def test_real_benchmark_reports_are_consistent(local_reports):
    result = vlh.audit_records(vlh.DEFAULT_BENCHMARKS_DIR, mock=False)

    assert result["ok"] is True, result["problems"]
    assert result["reports"] > 0
    # Legacy reports without an explicit label are surfaced as warnings only.
    assert result["warnings"]


def test_mock_records_are_consistent():
    result = vlh.audit_records(Path("unused"), mock=True)

    assert result["ok"] is True
    assert result["reports"] == len(vlh.MOCK_REPORTS)


def test_artifacts_are_verified_with_fake_ggufs(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    report = vlh.build_report(model_dir, tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False)

    assert report["artifacts"]["cli_helper:Q8_0"]["status"] == "verified"
    assert report["ok"] is True


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = vlh.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert vlh.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / vlh.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["records"]["ok"] is True
    assert payload["ok"] is True


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        vlh.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        vlh.main(["--mock", "--tasks", "nope"])
