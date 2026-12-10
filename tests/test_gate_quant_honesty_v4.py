"""Offline tests for the quant honesty gate v4."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gate_quant_honesty_v4 as gq4


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant in ("q8_0", "q4_k_m"):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / f"student.{quant}.gguf").write_bytes(f"fake-{quant}".encode())
    return root


def write_report(path: Path, model_path: str = "student-q4_k_m.gguf", **tier) -> Path:
    row = {
        "tier": "tier0_local_rig",
        "p95_latency_ms": 10.0,
        "mean_latency_ms": 5.0,
        "tokens_per_second": 1.0,
        "peak_rss_bytes": 1024,
        "artifact_bytes": 1024,
        **tier,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mock": False, "model_path": model_path, "tiers": [row]}), encoding="utf-8")
    return path


def test_a_clean_row_has_no_findings():
    problems, warnings = gq4.metric_problems(
        "r.json", {"tier": "t0", "p95_latency_ms": 10.0, "tokens_per_second": 5.0}, "tier"
    )

    assert problems == []
    assert warnings == []


def test_impossible_metrics_are_problems():
    problems, _ = gq4.metric_problems(
        "r.json",
        {"tier": "t0", "p95_latency_ms": 0, "tokens_per_second": -5.0, "mean_latency_ms": 10**9},
        "tier",
    )

    assert any("p95_latency_ms=0" in problem for problem in problems)
    assert any("tokens_per_second=-5.0" in problem for problem in problems)
    assert any("mean_latency_ms" in problem for problem in problems)


def test_zero_artifact_bytes_is_a_warning_not_a_failure():
    problems, warnings = gq4.metric_problems("r.json", {"tier": "t0", "artifact_bytes": 0}, "tier")

    assert problems == []
    assert warnings == ["r.json: t0 artifact size is not recorded (0 bytes)"]


def test_negative_artifact_bytes_is_a_problem():
    problems, _ = gq4.metric_problems("r.json", {"tier": "t0", "artifact_bytes": -1}, "tier")

    assert problems == ["r.json: t0 artifact_bytes=-1 is negative"]


def test_real_reports_are_plausible(local_reports):
    result = gq4.plausibility_audit(gq4.DEFAULT_BENCHMARKS_DIR, mock=False)

    assert result["ok"] is True, result["problems"]
    assert result["reports"] > 0
    assert result["warnings"]  # historical 0-byte artifact sizes are surfaced


def test_real_report_identity_is_clean(local_reports):
    result = gq4.identity_audit(gq4.DEFAULT_BENCHMARKS_DIR, ["Q8_0", "Q4_K_M"], mock=False)

    assert result["ok"] is True, result["problems"]
    assert result["rows"]


def test_a_candidate_listing_the_wrong_quant_gguf_is_an_identity_problem(tmp_path):
    report = {
        "mock": False,
        "candidates": [
            {"name": "q8_0", "quant": "q8_0", "gguf_files": [{"path": "x/student.q4_k_m.gguf"}]}
        ],
    }
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks" / "compare.json").write_text(json.dumps(report), encoding="utf-8")

    result = gq4.identity_audit(tmp_path / "benchmarks", ["Q8_0"], mock=False)

    assert result["ok"] is False
    assert "candidate q8_0 lists a q4_k_m gguf" in result["problems"][0]


def test_duplicate_candidate_names_are_an_identity_problem(tmp_path):
    report = {
        "mock": False,
        "candidates": [{"name": "q8_0"}, {"name": "q8_0"}],
    }
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks" / "compare.json").write_text(json.dumps(report), encoding="utf-8")

    result = gq4.identity_audit(tmp_path / "benchmarks", ["Q8_0"], mock=False)

    assert result["problems"] == ["compare.json: duplicate candidate names ['q8_0']"]


def test_an_unnamed_artifact_is_an_identity_problem(tmp_path):
    write_report(tmp_path / "benchmarks" / "q8.json", model_path="  ")

    result = gq4.identity_audit(tmp_path / "benchmarks", ["Q8_0"], mock=False)

    assert result["problems"] == ["q8.json: measured benchmark names no artifact"]


def test_identity_is_skipped_in_mock_mode():
    assert gq4.identity_audit(Path("unused"), ["Q8_0"], mock=True)["ok"] is True


def test_artifacts_are_verified_with_fake_ggufs(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    gate = gq4.build_gate(model_dir, tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False)

    assert gate["artifacts"]["cli_helper:Q8_0"]["status"] == "verified"


def test_gates_are_per_task():
    result = gq4.guardrail_rows(["json_formatter"])

    assert set(result) == {"json_formatter"}
    assert result["json_formatter"]["ok"] is True


def test_mock_mode_needs_no_files(capsys):
    assert gq4.main(["--mock"]) == 0

    assert "honesty v4 passed" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = gq4.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert gq4.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / gq4.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["schema_version"] == 4
    assert payload["ok"] is True


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        gq4.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        gq4.main(["--mock", "--tasks", "nope"])


def test_a_non_quant_candidate_name_is_not_compared_with_gguf_paths(tmp_path):
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks" / "compare.json").write_text(
        json.dumps(
            {
                "mock": False,
                "candidates": [
                    {"name": "student", "gguf_files": [{"path": "x/student.q4_k_m.gguf"}]}
                ],
            }
        ),
        encoding="utf-8",
    )

    result = gq4.identity_audit(tmp_path / "benchmarks", ["Q8_0"], mock=False)

    assert result["problems"] == []
