"""Offline tests for the release ledger verifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import verify_release_ledger as vrl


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


def stored(artifacts: dict, measured: list | None = None) -> dict:
    return {"artifacts": artifacts, "benchmarks": {"measured": measured or []}}


def test_ledger_collects_every_section(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    bench = tmp_path / "benchmarks"
    write_json(bench / "q8.json", benchmark("q8_0"))

    ledger = vrl.build_ledger(model_dir, bench, ["Q8_0", "Q4_K_M"], ["cli_helper"], mock=False)

    assert ledger["ok"] is True
    assert ledger["summary"]["artifacts_verified"] == 2
    assert ledger["guardrails"]["cli_helper"]["ok"] is True
    assert ledger["summary"]["measured_benchmarks"] == 1


def test_missing_artifacts_are_labelled(tmp_path):
    ledger = vrl.build_ledger(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False
    )

    assert ledger["ok"] is False
    assert ledger["unmeasured"][0]["label"].startswith("unmeasured:")


def test_mock_artifacts_are_labelled_not_verified(tmp_path):
    ledger = vrl.build_ledger(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )

    assert ledger["mock"] is True
    assert ledger["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"
    assert ledger["ok"] is True


def test_no_previous_ledger_is_not_drift(tmp_path):
    current = vrl.build_ledger(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )

    freshness = vrl.verify_against(None, current)

    assert freshness["existing"] is False
    assert freshness["ok"] is True
    assert freshness["added"] == ["cli_helper:Q8_0"]


def test_identical_ledgers_have_no_drift(tmp_path):
    current = vrl.build_ledger(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )

    freshness = vrl.verify_against(json.loads(json.dumps(current)), current)

    assert freshness["ok"] is True
    assert freshness["problems"] == []


def test_changed_checksum_is_drift():
    previous = stored({"cli_helper:Q8_0": {"status": "verified", "sha256": "aaa"}})
    current = stored({"cli_helper:Q8_0": {"status": "verified", "sha256": "bbb"}})

    freshness = vrl.verify_against(previous, current)

    assert freshness["ok"] is False
    assert freshness["changed"] == ["cli_helper:Q8_0"]
    assert freshness["problems"] == ["artifact changed: cli_helper:Q8_0"]


def test_removed_artifact_is_drift():
    previous = stored({"cli_helper:Q8_0": {"status": "verified", "sha256": "aaa"}})
    current = stored({})

    freshness = vrl.verify_against(previous, current)

    assert freshness["ok"] is False
    assert freshness["removed"] == ["cli_helper:Q8_0"]


def test_new_artifact_is_an_addition_not_drift():
    previous = stored({})
    current = stored({"cli_helper:Q8_0": {"status": "verified", "sha256": "aaa"}})

    freshness = vrl.verify_against(previous, current)

    assert freshness["ok"] is True
    assert freshness["added"] == ["cli_helper:Q8_0"]


def test_unmeasured_to_verified_is_an_improvement():
    previous = stored({"cli_helper:Q8_0": {"status": "missing", "label": "unmeasured: gone"}})
    current = stored({"cli_helper:Q8_0": {"status": "verified", "sha256": "aaa"}})

    freshness = vrl.verify_against(previous, current)

    assert freshness["ok"] is True
    assert freshness["improved"] == ["cli_helper:Q8_0"]


def test_disappeared_benchmark_entry_is_drift():
    entry = {"report": "artifacts/benchmarks/q8.json", "quant": "Q8_0"}
    previous = stored({}, [entry])
    current = stored({}, [])

    freshness = vrl.verify_against(previous, current)

    assert freshness["ok"] is False
    assert freshness["benchmark_regressions"] == ["artifacts/benchmarks/q8.json"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = vrl.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "freshness:" in out


def test_real_run_writes_then_verifies_the_same_ledger(tmp_path, capsys):
    model_dir = make_model_dir(tmp_path / "models")
    output = tmp_path / "out"
    args = [
        "--model-dir", str(model_dir),
        "--benchmarks-dir", str(tmp_path / "none"),
        "--quants", "Q8_0", "--tasks", "cli_helper",
        "--output-dir", str(output),
    ]

    assert vrl.main(args) == 0
    assert (output / vrl.LEDGER_NAME).is_file()

    assert vrl.main(args) == 0
    assert "freshness: no drift" in capsys.readouterr().out


def test_explicit_ledger_drift_sets_the_exit_code(tmp_path, capsys):
    model_dir = make_model_dir(tmp_path / "models")
    old = stored({"cli_helper:Q8_0": {"status": "verified", "sha256": "deadbeef"}})
    ledger = write_json(tmp_path / "old-ledger.json", old)
    output = tmp_path / "out"

    code = vrl.main(
        [
            "--model-dir", str(model_dir),
            "--benchmarks-dir", str(tmp_path / "none"),
            "--quants", "Q8_0", "--tasks", "cli_helper",
            "--ledger", str(ledger),
            "--output-dir", str(output),
        ]
    )

    assert code == 1
    assert "DRIFT artifact changed: cli_helper:Q8_0" in capsys.readouterr().out


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        vrl.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        vrl.main(["--mock", "--tasks", "nope"])
