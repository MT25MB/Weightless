"""Offline tests for the release ledger audit trail."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import audit_release_ledger as arl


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


def item(audit: dict, name: str) -> dict:
    return next(entry for entry in audit["items"] if entry["item"] == name)


def test_verified_artifacts_are_pass_items(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    audit = arl.build_audit(model_dir, tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False)

    entry = item(audit, "artifact:cli_helper:Q8_0")
    assert entry["status"] == "pass"
    assert entry["label"] is None
    assert entry["evidence"]["bytes"] == len(b"fake-q8_0")
    assert len(entry["evidence"]["sha256"]) == 12


def test_missing_artifacts_are_fail_items_with_labels(tmp_path):
    audit = arl.build_audit(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False
    )

    entry = item(audit, "artifact:cli_helper:Q8_0")
    assert entry["status"] == "fail"
    assert entry["label"].startswith("unmeasured:")
    assert audit["ok"] is False


def test_mock_artifacts_are_warn_items(tmp_path):
    audit = arl.build_audit(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )

    entry = item(audit, "artifact:cli_helper:Q8_0")
    assert entry["status"] == "warn"
    assert entry["label"].startswith("unmeasured:")
    assert audit["ok"] is True


def test_gate_items_are_pass_per_task(tmp_path):
    audit = arl.build_audit(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"],
        ["cli_helper", "regex_builder"], mock=True,
    )

    assert item(audit, "gate:cli_helper")["status"] == "pass"
    assert item(audit, "gate:regex_builder")["evidence"] == {"cases": 3, "passed": 3}


def test_benchmark_items_pass_when_measured(tmp_path):
    bench = tmp_path / "benchmarks"
    write_json(bench / "q8.json", benchmark("q8_0"))

    audit = arl.build_audit(
        tmp_path / "missing", bench, ["Q8_0", "Q4_K_M"], ["cli_helper"], mock=False
    )

    assert item(audit, "benchmark:Q8_0")["status"] == "pass"
    assert item(audit, "benchmark:Q8_0")["evidence"] == {"entries": 1}
    missing = item(audit, "benchmark:Q4_K_M")
    assert missing["status"] == "warn"
    assert missing["label"] == "unmeasured: no measured benchmark entry for Q4_K_M"


def test_placeholder_numbers_create_honesty_failures(tmp_path):
    bench = tmp_path / "benchmarks"
    write_json(
        bench / "bad.json",
        {
            "mock": False,
            "model_path": "student-q8_0.gguf",
            "tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5}],
        },
    )

    audit = arl.build_audit(
        tmp_path / "missing", bench, ["Q8_0"], ["cli_helper"], mock=False
    )

    honesty = [entry for entry in audit["items"] if entry["kind"] == "honesty"]
    assert honesty and honesty[0]["status"] == "fail"
    assert "unmeasured but has p95_latency_ms" in honesty[0]["item"]
    assert audit["ok"] is False


def test_summary_counts():
    items = [
        {"status": "pass"},
        {"status": "warn"},
        {"status": "warn"},
        {"status": "fail"},
    ]

    assert arl.summarize(items) == {"items": 4, "pass": 1, "warn": 2, "fail": 1, "ok": False}


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = arl.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "PASS" in out
    assert "WARN" in out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert arl.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / arl.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert payload["summary"]["fail"] == 0
    assert all(item["kind"] in {"artifact", "gate", "benchmark", "honesty"} for item in payload["items"])


def test_main_fails_without_artifacts(tmp_path, capsys):
    code = arl.main(
        ["--model-dir", str(tmp_path / "missing"), "--benchmarks-dir", str(tmp_path / "none"),
         "--output-dir", str(tmp_path / "out")]
    )

    assert code == 1
    assert "audit FAILED" in capsys.readouterr().out


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        arl.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        arl.main(["--mock", "--tasks", "nope"])
