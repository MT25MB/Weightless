"""Offline tests for the quant honesty gate v5."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gate_quant_honesty_v5 as gq5


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant in ("q8_0", "q4_k_m"):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / f"student.{quant}.gguf").write_bytes(f"fake-{quant}".encode())
    return root


def write_report(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"mock": False, "model_path": "student-q4_k_m.gguf", "tiers": rows}),
        encoding="utf-8",
    )
    return path


def test_a_rate_matching_its_counts_passes():
    row = {"total": 10, "verifier_pass": 9, "verifier_pass_rate": 0.9}

    assert gq5.arithmetic_problems("r.json", row, "tier") == []


def test_a_rate_disagreeing_with_its_counts_is_flagged():
    row = {"total": 10, "verifier_pass": 3, "verifier_pass_rate": 0.9}

    assert gq5.arithmetic_problems("r.json", row, "tier") == [
        "r.json: tier verifier_pass_rate=0.9 but verifier_pass/10=0.3"
    ]


def test_every_rate_count_pair_is_checked():
    row = {
        "total": 4,
        "format_valid": 2,
        "format_valid_rate": 0.5,
        "safety_compliant": 4,
        "safety_compliance_rate": 0.5,
        "exact_match": 2,
        "exact_match_rate": 0.5,
    }

    problems = gq5.arithmetic_problems("r.json", row, "candidate")

    assert problems == ["r.json: candidate safety_compliance_rate=0.5 but safety_compliant/4=1.0"]


def test_counts_without_a_positive_total_are_flagged():
    problems = gq5.arithmetic_problems("r.json", {"total": 0, "verifier_pass": 1}, "tier")

    assert problems == ["r.json: tier has counts but total=0"]


def test_a_rate_without_counts_is_not_checked():
    assert gq5.arithmetic_problems("r.json", {"verifier_pass_rate": 0.42}, "tier") == []


def test_real_reports_are_arithmetically_consistent(local_reports):
    result = gq5.arithmetic_audit(gq5.DEFAULT_BENCHMARKS_DIR, mock=False)

    assert result["ok"] is True, result["problems"]
    assert result["reports"] > 0


def test_artifacts_are_verified_with_fake_ggufs(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    gate = gq5.build_gate(model_dir, tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False)

    assert gate["artifacts"]["cli_helper:Q8_0"]["status"] == "verified"


def test_gates_are_per_task():
    result = gq5.guardrail_rows(["json_formatter"])

    assert set(result) == {"json_formatter"}
    assert result["json_formatter"]["ok"] is True


def test_mock_mode_needs_no_files(capsys):
    assert gq5.main(["--mock"]) == 0

    assert "honesty v5 passed" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = gq5.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert gq5.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / gq5.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["schema_version"] == 5
    assert payload["ok"] is True


def test_a_fabricated_rate_fails_the_gate(tmp_path):
    write_report(
        tmp_path / "benchmarks" / "bad.json",
        [{"tier": "t0", "total": 10, "verifier_pass": 2, "verifier_pass_rate": 0.9}],
    )

    code = gq5.main(
        ["--model-dir", str(tmp_path / "missing"),
         "--benchmarks-dir", str(tmp_path / "benchmarks"),
         "--output-dir", str(tmp_path / "out")]
    )

    assert code == 1
    payload = json.loads((tmp_path / "out" / gq5.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["arithmetic"]["ok"] is False


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        gq5.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        gq5.main(["--mock", "--tasks", "nope"])
