"""Offline tests for the parity/benchmark ledger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import sync_parity_ledger as spl


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant, name in (("q8_0", "student.q8_0.gguf"), ("q4_k_m", "student.q4_k_m.gguf")):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / name).write_bytes(f"fake-{quant}".encode())
    return root


def benchmark_payload(quant: str, *, mock: bool = False) -> dict:
    return {
        "mock": mock,
        "model_path": f"D:/Weightless/v0.1.0/student-{quant}.gguf",
        "tiers": [
            {
                "tier": "tier0_local_rig",
                "p95_latency_ms": 776.55,
                "tokens_per_second": 58.6,
                "peak_rss_bytes": 206 * 1024**2,
            }
        ],
    }


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def make_benchmarks(root: Path, quants=("q8_0", "q4_k_m")) -> Path:
    directory = root / "benchmarks"
    for quant in quants:
        write_json(directory / f"{quant}.json", benchmark_payload(quant))
    return directory


def test_full_parity_when_artifacts_and_benchmarks_exist(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    benchmarks = make_benchmarks(tmp_path)

    ledger = spl.build_ledger(model_dir, benchmarks)

    assert ledger["summary"]["parity"] == 6
    assert ledger["summary"]["unmeasured"] == 0
    assert all(entry["label"] is None for entry in ledger["entries"])
    entry = ledger["entries"][0]
    assert entry["artifact"]["sha256"] == hashlib.sha256(b"fake-q8_0").hexdigest()
    assert entry["benchmarks"][0]["tier"] == "tier0_local_rig"


def test_gates_are_embedded_in_the_ledger(tmp_path):
    ledger = spl.build_ledger(tmp_path / "missing", tmp_path / "benchmarks")

    assert ledger["gates"] == {"ok": True, "cases": 12}


def test_missing_benchmark_is_labelled_unmeasured(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    benchmarks = make_benchmarks(tmp_path, quants=("q8_0",))

    ledger = spl.build_ledger(model_dir, benchmarks)

    q4 = [entry for entry in ledger["entries"] if entry["quant"] == "Q4_K_M"]
    assert all(entry["status"] == "artifact_only" for entry in q4)
    assert all(entry["label"] == "unmeasured: no benchmark entry for Q4_K_M" for entry in q4)


def test_missing_artifact_is_labelled_unmeasured(tmp_path):
    benchmarks = make_benchmarks(tmp_path)

    ledger = spl.build_ledger(tmp_path / "missing", benchmarks)

    assert ledger["summary"]["benchmark_only"] == 6
    assert all(
        entry["label"].startswith("unmeasured: no verified")
        for entry in ledger["entries"]
    )


def test_missing_both(tmp_path):
    ledger = spl.build_ledger(tmp_path / "missing", tmp_path / "benchmarks")

    assert ledger["summary"]["missing_both"] == 6
    assert ledger["summary"]["unmeasured"] == 6


def test_mock_reports_are_ignored(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    benchmarks = tmp_path / "benchmarks"
    write_json(benchmarks / "mock.json", benchmark_payload("q8_0", mock=True))

    ledger = spl.build_ledger(model_dir, benchmarks)

    assert ledger["summary"]["parity"] == 0
    assert ledger["summary"]["artifact_only"] == 6


def test_placeholder_numbers_fail_the_ledger(tmp_path, capsys):
    model_dir = make_model_dir(tmp_path / "models")
    benchmarks = tmp_path / "benchmarks"
    write_json(
        benchmarks / "bad.json",
        {
            "mock": False,
            "model_path": "student-q8_0.gguf",
            "tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5}],
        },
    )

    code = spl.main(
        [
            "--model-dir", str(model_dir),
            "--benchmarks-dir", str(benchmarks),
            "--output-dir", str(tmp_path / "out"),
        ]
    )

    assert code == 1
    assert "benchmark labels ok=False" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path, capsys):
    output = tmp_path / "out"

    code = spl.main(
        [
            "--model-dir", str(tmp_path / "missing"),
            "--benchmarks-dir", str(tmp_path / "benchmarks"),
            "--output-dir", str(output),
            "--dry-run",
        ]
    )

    assert code == 0
    assert not output.exists()
    assert "[dry-run]" in capsys.readouterr().out


def test_ledger_is_written(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    benchmarks = make_benchmarks(tmp_path)
    output = tmp_path / "out"

    code = spl.main(
        [
            "--model-dir", str(model_dir),
            "--benchmarks-dir", str(benchmarks),
            "--output-dir", str(output),
        ]
    )

    assert code == 0
    payload = json.loads((output / spl.LEDGER_NAME).read_text(encoding="utf-8"))
    assert payload["summary"]["parity"] == 6
    assert len(payload["entries"]) == 6
    assert payload["gates"]["ok"] is True
