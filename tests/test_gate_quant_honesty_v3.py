"""Offline tests for the quant honesty gate v3."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gate_quant_honesty_v3 as gq3
from scripts.export_quant import human_size


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant in ("q8_0", "q4_k_m"):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / f"student.{quant}.gguf").write_bytes(f"fake-{quant}".encode())
    return root


def write_report(path: Path, *, mock: bool = False, **overrides) -> Path:
    payload = {
        "generated_at": "2026-12-09T00:00:00Z",
        "mock": mock,
        "model_path": "student-q4_k_m.gguf",
        "system": {"cpu": "test", "ram_bytes": 1024},
        "all_tiers_pass": True,
        "tiers": [
            {
                "tier": "tier0_local_rig",
                "passed": True,
                "gates": {"latency": True},
                "p95_latency_ms": 10.0,
                "mean_latency_ms": 5.0,
                "tokens_per_second": 1.0,
                "artifact_bytes": 1024,
                "artifact_human": human_size(1024),
            }
        ],
    }
    payload.update(overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_a_complete_report_has_no_metadata_problems():
    report = {
        "generated_at": "t",
        "model_path": "m",
        "system": {"cpu": "x"},
        "all_tiers_pass": True,
        "tiers": [{"passed": True}],
    }

    assert gq3.metadata_problems("r.json", report) == []


def test_missing_fields_are_flagged():
    problems = gq3.metadata_problems("r.json", {"tiers": [{"passed": True}]})

    assert "r.json: missing generated_at" in problems
    assert "r.json: missing model_path" in problems
    assert "r.json: missing system metadata (unreproducible)" in problems
    assert "r.json: missing explicit all_tiers_pass" in problems


def test_all_tiers_pass_must_agree_with_the_tiers():
    report = {
        "generated_at": "t",
        "model_path": "m",
        "system": {"cpu": "x"},
        "all_tiers_pass": True,
        "tiers": [{"passed": True}, {"passed": False}],
    }

    assert gq3.metadata_problems("r.json", report) == [
        "r.json: all_tiers_pass=True but its tiers say False"
    ]


def test_mock_reports_are_exempt_from_metadata_checks(tmp_path):
    write_report(tmp_path / "benchmarks" / "mock.json", mock=True, system=None)

    result = gq3.audit_metadata(tmp_path / "benchmarks", mock=False)

    assert result["measured_reports"] == 0
    assert result["ok"] is True


def test_real_reports_are_reproducible(local_reports):
    result = gq3.audit_metadata(gq3.DEFAULT_BENCHMARKS_DIR, mock=False)

    assert result["ok"] is True, result["problems"]
    assert result["measured_reports"] > 0


def test_records_reuse_the_v2_invariants(tmp_path):
    write_report(
        tmp_path / "benchmarks" / "bad.json",
        tiers=[{"tier": "t0", "p95_latency_ms": 1.0, "mean_latency_ms": 2.0}],
    )

    result = gq3.audit_records(tmp_path / "benchmarks", mock=False)

    assert result["ok"] is False
    assert any("p95=1.0 is below mean=2.0" in problem for problem in result["problems"])


def test_artifacts_are_verified_with_fake_ggufs(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    gate = gq3.build_gate(model_dir, tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False)

    assert gate["artifacts"]["cli_helper:Q8_0"]["status"] == "verified"
    assert gate["metadata"]["ok"] is True


def test_gates_are_per_task():
    result = gq3.guardrail_rows(["regex_builder"])

    assert set(result) == {"regex_builder"}
    assert result["regex_builder"]["ok"] is True


def test_mock_mode_needs_no_files(capsys):
    assert gq3.main(["--mock"]) == 0

    assert "honesty v3 passed" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = gq3.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert gq3.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / gq3.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["schema_version"] == 3
    assert payload["ok"] is True


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        gq3.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        gq3.main(["--mock", "--tasks", "nope"])
