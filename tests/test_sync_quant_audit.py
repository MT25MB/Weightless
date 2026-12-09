"""Offline tests for the quantization audit sync."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import sync_quant_audit as sqa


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


def test_audit_collects_artifacts_guardrails_and_benchmarks(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    bench = tmp_path / "benchmarks"
    write_json(bench / "q8.json", benchmark("q8_0"))

    audit = sqa.build_audit(model_dir, bench, ["Q8_0", "Q4_K_M"], ["cli_helper"], mock=False)

    assert audit["ok"] is True
    assert audit["summary"]["artifacts_verified"] == 2
    assert audit["guardrails"]["cli_helper"]["ok"] is True
    assert len(audit["benchmarks"]["measured"]) == 1


def test_missing_artifacts_are_labelled_unmeasured(tmp_path):
    audit = sqa.build_audit(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False
    )

    assert audit["ok"] is False
    assert audit["unmeasured"][0]["label"].startswith("unmeasured:")
    assert audit["summary"]["unmeasured_labels"] >= 1


def test_mock_artifacts_are_labelled_not_verified(tmp_path):
    audit = sqa.build_audit(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )

    assert audit["mock"] is True
    assert audit["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"
    assert audit["ok"] is True


def test_guardrails_are_per_task():
    rows = sqa.guardrail_rows(["cli_helper", "regex_builder"])

    assert set(rows) == {"cli_helper", "regex_builder"}
    assert all(entry["cases"] == 3 and entry["ok"] for entry in rows.values())


def test_diff_without_a_previous_snapshot_lists_every_row(tmp_path):
    audit = sqa.build_audit(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )

    diff = sqa.diff_audits(None, audit)

    assert diff["existing"] is False
    assert diff["added"] == ["cli_helper:Q8_0"]


def test_diff_detects_changed_removed_and_added_rows(tmp_path):
    previous = {
        "artifacts": {
            "cli_helper:Q8_0": {"status": "verified", "sha256": "a"},
            "cli_helper:Q4_K_M": {"status": "verified", "sha256": "b"},
        },
        "guardrails": {"cli_helper": {"ok": True}},
        "benchmarks": {"measured": []},
        "summary": {"measured_benchmarks": 0},
    }
    current = sqa.build_audit(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )
    current["artifacts"] = {
        "cli_helper:Q8_0": {"status": "verified", "sha256": "c"},
        "regex_builder:Q8_0": {"status": "mock"},
    }
    current["guardrails"]["cli_helper"]["ok"] = False

    diff = sqa.diff_audits(previous, current)

    assert diff["existing"] is True
    assert diff["changed"] == ["cli_helper:Q8_0"]
    assert diff["removed"] == ["cli_helper:Q4_K_M"]
    assert diff["added"] == ["regex_builder:Q8_0"]
    assert diff["guardrails_changed"] == ["cli_helper"]
    assert diff["unchanged"] is False


def test_second_sync_is_reported_as_unchanged(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    output = tmp_path / "out"
    first = sqa.build_audit(model_dir, tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False)
    write_json(output / sqa.AUDIT_NAME, first)

    second = sqa.build_audit(model_dir, tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False)
    diff = sqa.diff_audits(sqa.read_audit(output / sqa.AUDIT_NAME), second)

    assert diff["unchanged"] is True


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = sqa.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "sync:" in out


def test_real_sync_writes_the_snapshot(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    output = tmp_path / "out"

    code = sqa.main(
        ["--model-dir", str(model_dir), "--benchmarks-dir", str(tmp_path / "none"),
         "--quants", "Q8_0", "--tasks", "cli_helper", "--output-dir", str(output)]
    )

    assert code == 0
    payload = json.loads((output / sqa.AUDIT_NAME).read_text(encoding="utf-8"))
    assert payload["summary"]["artifacts_verified"] == 1


def test_failing_audit_sets_the_exit_code(tmp_path):
    code = sqa.main(
        ["--model-dir", str(tmp_path / "missing"), "--benchmarks-dir", str(tmp_path / "none"),
         "--output-dir", str(tmp_path / "out")]
    )

    assert code == 1


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        sqa.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        sqa.main(["--mock", "--tasks", "nope"])
