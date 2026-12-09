"""Offline tests for the release manifest gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gate_release_manifest as grm


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant, name in (("q8_0", "student.q8_0.gguf"), ("q4_k_m", "student.q4_k_m.gguf")):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / name).write_bytes(f"fake-{quant}".encode())
    return root


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def benchmark(quant: str, *, mock: bool = False) -> dict:
    return {
        "mock": mock,
        "model_path": f"student-{quant}.gguf",
        "tiers": [{"tier": "tier0_local_rig", "p95_latency_ms": 1.0, "tokens_per_second": 1.0, "peak_rss_bytes": 1024}],
    }


def good_manifest(tmp_path: Path) -> dict:
    model_dir = make_model_dir(tmp_path / "models")
    bench = tmp_path / "benchmarks"
    write_json(bench / "q4.json", benchmark("q4_k_m"))
    return grm.build_manifest(model_dir, bench, ["Q8_0", "Q4_K_M"], ["cli_helper"], mock=False)


def test_a_fresh_manifest_is_self_consistent(tmp_path):
    manifest = good_manifest(tmp_path)

    assert manifest["ok"] is True
    assert grm.validate_manifest(manifest) == []
    assert manifest["summary"]["measured_benchmarks"] == 1


def test_missing_artifacts_are_labelled_and_still_self_consistent(tmp_path):
    manifest = grm.build_manifest(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False
    )

    assert manifest["ok"] is False
    assert manifest["unmeasured"][0]["label"].startswith("unmeasured:")
    # An honest manifest may say "not ok"; it must never contradict itself.
    assert grm.validate_manifest(manifest) == []


def test_mock_artifacts_are_labelled_not_verified(tmp_path):
    manifest = grm.build_manifest(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )

    assert manifest["mock"] is True
    assert manifest["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"
    assert manifest["ok"] is True


def test_verified_row_without_a_checksum_is_invalid(tmp_path):
    manifest = good_manifest(tmp_path)
    manifest["artifacts"]["cli_helper:Q8_0"]["sha256"] = ""

    problems = grm.validate_manifest(manifest)

    assert any("verified without a SHA-256" in problem for problem in problems)


def test_unmeasured_row_with_numbers_is_invalid(tmp_path):
    manifest = grm.build_manifest(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )
    manifest["artifacts"]["cli_helper:Q8_0"]["bytes"] = 1024

    problems = grm.validate_manifest(manifest)

    assert any("unmeasured row carries numbers" in problem for problem in problems)


def test_summary_counts_must_match_the_rows(tmp_path):
    manifest = good_manifest(tmp_path)
    manifest["summary"]["artifacts_verified"] = 99

    problems = grm.validate_manifest(manifest)

    assert any("summary artifacts_verified" in problem for problem in problems)


def test_ok_flag_must_agree_with_the_sections(tmp_path):
    manifest = good_manifest(tmp_path)
    manifest["ok"] = False

    problems = grm.validate_manifest(manifest)

    assert any("ok flag" in problem for problem in problems)


def test_measured_benchmark_without_figures_is_invalid(tmp_path):
    manifest = good_manifest(tmp_path)
    manifest["benchmarks"]["measured"][0]["p95_latency_ms"] = None

    problems = grm.validate_manifest(manifest)

    assert any("measured without figures" in problem for problem in problems)


def test_placeholder_numbers_make_the_manifest_not_ok(tmp_path):
    bench = tmp_path / "benchmarks"
    write_json(
        bench / "bad.json",
        {
            "mock": False,
            "model_path": "student-q8_0.gguf",
            "tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5}],
        },
    )
    manifest = grm.build_manifest(
        tmp_path / "missing", bench, ["Q8_0"], ["cli_helper"], mock=False
    )

    assert manifest["ok"] is False
    assert manifest["benchmarks"]["placeholder_problems"]


def test_gates_are_per_task(tmp_path):
    manifest = grm.build_manifest(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"],
        ["cli_helper", "regex_builder"], mock=True,
    )

    assert set(manifest["gates"]) == {"cli_helper", "regex_builder"}
    assert all(entry["ok"] for entry in manifest["gates"].values())


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = grm.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "manifest valid" in out


def test_manifest_is_written(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    output = tmp_path / "out"

    code = grm.main(
        ["--model-dir", str(model_dir), "--benchmarks-dir", str(tmp_path / "none"),
         "--quants", "Q8_0", "--tasks", "cli_helper", "--output-dir", str(output)]
    )

    assert code == 0
    payload = json.loads((output / grm.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert payload["validation"]["ok"] is True
    assert payload["artifacts"]["cli_helper:Q8_0"]["status"] == "verified"


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        grm.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        grm.main(["--mock", "--tasks", "nope"])
