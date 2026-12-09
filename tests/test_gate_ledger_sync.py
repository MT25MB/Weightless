"""Offline tests for the ledger sync gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gate_ledger_sync as gls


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


def test_a_complete_set_syncs_cleanly(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    bench = tmp_path / "benchmarks"
    write_json(bench / "q8.json", benchmark("q8_0"))
    write_json(bench / "q4.json", benchmark("q4_k_m"))

    ledger = gls.build_ledger(model_dir, bench, ["Q8_0", "Q4_K_M"], ["cli_helper"], mock=False)

    assert ledger["ok"] is True
    assert ledger["cross_checks"] == {"ok": True, "problems": [], "labels": []}
    assert ledger["summary"]["measured_benchmarks"] == 2


def test_benchmark_without_an_artifact_is_a_cross_problem(tmp_path):
    bench = tmp_path / "benchmarks"
    write_json(bench / "q8.json", benchmark("q8_0"))

    ledger = gls.build_ledger(
        tmp_path / "missing", bench, ["Q8_0"], ["cli_helper"], mock=False
    )

    assert ledger["ok"] is False
    assert "benchmark for Q8_0 but no verified artifact" in ledger["cross_checks"]["problems"]


def test_artifact_without_a_benchmark_is_labelled_not_failed(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    ledger = gls.build_ledger(
        model_dir, tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False
    )

    assert ledger["ok"] is True
    assert any(
        item["label"] == "unmeasured: verified Q8_0 artifact has no measured benchmark"
        for item in ledger["unmeasured"]
    )


def test_missing_artifacts_are_labelled(tmp_path):
    ledger = gls.build_ledger(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False
    )

    assert ledger["ok"] is False
    assert ledger["artifacts"]["cli_helper:Q8_0"]["label"].startswith("unmeasured:")


def test_mock_artifacts_are_labelled_not_verified(tmp_path):
    ledger = gls.build_ledger(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )

    assert ledger["mock"] is True
    assert ledger["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"
    assert ledger["ok"] is True


def test_placeholder_numbers_fail_the_ledger(tmp_path):
    bench = tmp_path / "benchmarks"
    write_json(
        bench / "bad.json",
        {
            "mock": False,
            "model_path": "student-q8_0.gguf",
            "tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5}],
        },
    )

    ledger = gls.build_ledger(
        tmp_path / "missing", bench, ["Q8_0"], ["cli_helper"], mock=False
    )

    assert ledger["ok"] is False
    assert ledger["benchmarks"]["placeholder_problems"]


def test_diff_against_the_stored_ledger(tmp_path):
    ledger = gls.build_ledger(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )

    assert gls.diff_ledgers(None, ledger)["existing"] is False
    assert gls.diff_ledgers(json.loads(json.dumps(ledger)), ledger)["unchanged"] is True
    changed = json.loads(json.dumps(ledger))
    changed["summary"]["artifacts_verified"] = 99
    diff = gls.diff_ledgers(changed, ledger)
    assert diff["unchanged"] is False
    assert diff["summary_changes"]["artifacts_verified"] == [99, 0]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = gls.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "sync:" in out


def test_ledger_is_written_and_second_sync_matches(tmp_path, capsys):
    output = tmp_path / "out"
    args = ["--mock", "--output-dir", str(output)]

    assert gls.main(args) == 0
    assert (output / gls.LEDGER_NAME).is_file()
    assert gls.main(args) == 0
    assert "stored ledger already matches" in capsys.readouterr().out


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        gls.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        gls.main(["--mock", "--tasks", "nope"])
