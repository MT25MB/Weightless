"""Offline tests for the artifact integrity sync."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from scripts import sync_artifact_integrity as sai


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


def benchmark(quant: str, artifact_bytes: int, *, mock: bool = False) -> dict:
    return {
        "mock": mock,
        "model_path": f"student-{quant}.gguf",
        "tiers": [
            {
                "tier": "tier0_local_rig",
                "p95_latency_ms": 1.0,
                "tokens_per_second": 1.0,
                "peak_rss_bytes": 1024,
                "artifact_bytes": artifact_bytes,
            }
        ],
    }


def test_reconcile_matches_disk_and_report():
    rows = sai.reconcile(
        {"cli_helper:Q8_0": {"bytes": 100}},
        {"Q8_0": {"report": "r.json", "artifact_bytes": 100}},
        ["Q8_0"],
    )

    assert rows[0]["status"] == "match"
    assert rows[0]["detail"] is None


def test_reconcile_is_stale_when_sizes_differ():
    rows = sai.reconcile(
        {"cli_helper:Q8_0": {"bytes": 100}},
        {"Q8_0": {"report": "r.json", "artifact_bytes": 90}},
        ["Q8_0"],
    )

    assert rows[0]["status"] == "stale"
    assert "ran on 90 B" in rows[0]["detail"]
    assert "disk has [100]" in rows[0]["detail"]


def test_reconcile_labels_unmeasured_sides():
    no_artifact = sai.reconcile({}, {"Q8_0": {"report": "r", "artifact_bytes": 1}}, ["Q8_0"])
    no_report = sai.reconcile({"cli_helper:Q8_0": {"bytes": 100}}, {}, ["Q8_0"])

    assert no_artifact[0]["detail"] == "unmeasured: no verified artifact on disk"
    assert no_report[0]["detail"] == "unmeasured: no measured report with artifact_bytes"


def test_newest_measured_report_wins(tmp_path):
    old = write_json(tmp_path / "old.json", benchmark("q8_0", 10))
    new = write_json(tmp_path / "new.json", benchmark("q8_0", 20))
    write_json(tmp_path / "mock.json", benchmark("q8_0", 30, mock=True))
    os.utime(old, (1000, 1000))
    os.utime(new, (2000, 2000))

    fingerprints = sai.newest_report_fingerprints(tmp_path)

    assert fingerprints == {"Q8_0": {"report": new.as_posix(), "artifact_bytes": 20}}


def test_a_matching_artifact_and_report_sync_cleanly(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    size = len(b"fake-q8_0")
    bench = tmp_path / "benchmarks"
    write_json(bench / "q8.json", benchmark("q8_0", size))

    snapshot = sai.build_snapshot(model_dir, bench, ["Q8_0"], ["cli_helper"], mock=False)

    assert snapshot["ok"] is True
    assert snapshot["summary"]["reconciled"] == 1
    assert snapshot["summary"]["stale"] == 0
    assert snapshot["reconciliation"][0]["status"] == "match"


def test_a_stale_benchmark_fails_the_sync(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    bench = tmp_path / "benchmarks"
    write_json(bench / "q8.json", benchmark("q8_0", 1))

    snapshot = sai.build_snapshot(model_dir, bench, ["Q8_0"], ["cli_helper"], mock=False)

    assert snapshot["ok"] is False
    assert snapshot["summary"]["stale"] == 1


def test_missing_artifacts_are_labelled(tmp_path):
    snapshot = sai.build_snapshot(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False
    )

    assert snapshot["ok"] is False
    assert any(item["label"].startswith("unmeasured:") for item in snapshot["unmeasured"])


def test_mock_artifacts_are_labelled_not_verified(tmp_path):
    snapshot = sai.build_snapshot(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )

    assert snapshot["mock"] is True
    assert snapshot["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"
    assert snapshot["ok"] is True


def test_placeholder_numbers_fail_the_snapshot(tmp_path):
    bench = tmp_path / "benchmarks"
    write_json(
        bench / "bad.json",
        {
            "mock": False,
            "model_path": "student-q8_0.gguf",
            "tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5}],
        },
    )

    snapshot = sai.build_snapshot(
        tmp_path / "missing", bench, ["Q8_0"], ["cli_helper"], mock=False
    )

    assert snapshot["ok"] is False
    assert snapshot["benchmarks"]["placeholder_problems"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = sai.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_snapshot_is_written(tmp_path):
    output = tmp_path / "out"

    assert sai.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / sai.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["summary"]["reconciled"] == 0
    assert payload["summary"]["unmeasured_labels"] >= 1


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        sai.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        sai.main(["--mock", "--tasks", "nope"])
