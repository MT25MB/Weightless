"""Offline tests for the pre-push ledger audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import audit_prepush_ledger as apl


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant in ("q8_0", "q4_k_m"):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / f"student.{quant}.gguf").write_bytes(f"fake-{quant}".encode())
    return root


def write_report(path: Path, quant: str, artifact_bytes: int, *, mock: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "mock": mock,
                "model_path": f"student-{quant}.gguf",
                "tiers": [{"tier": "tier0_local_rig", "artifact_bytes": artifact_bytes}],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_a_matching_report_and_artifact_are_clean(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    bench = tmp_path / "benchmarks"
    write_report(bench / "q8.json", "q8_0", len(b"fake-q8_0"))

    audit = apl.build_audit(model_dir, bench, tmp_path / "none.json", ["Q8_0"], ["cli_helper"], mock=False)

    assert audit["ok"] is True
    assert audit["summary"]["reconciled"] == 1
    assert audit["summary"]["stale"] == 0


def test_a_stale_report_fails_the_audit(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    bench = tmp_path / "benchmarks"
    write_report(bench / "q8.json", "q8_0", 1)

    audit = apl.build_audit(model_dir, bench, tmp_path / "none.json", ["Q8_0"], ["cli_helper"], mock=False)

    assert audit["ok"] is False
    assert audit["summary"]["stale"] == 1


def test_missing_artifacts_are_labelled(tmp_path):
    audit = apl.build_audit(
        tmp_path / "missing", tmp_path / "none", tmp_path / "none.json",
        ["Q8_0"], ["cli_helper"], mock=False,
    )

    assert audit["ok"] is False
    assert audit["unmeasured"][0]["label"].startswith("unmeasured:")


def test_mock_artifacts_are_labelled_not_verified(tmp_path):
    audit = apl.build_audit(
        tmp_path / "missing", tmp_path / "none", tmp_path / "none.json",
        ["Q8_0"], ["cli_helper"], mock=True,
    )

    assert audit["mock"] is True
    assert audit["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"
    assert audit["ok"] is True


def test_placeholder_numbers_fail_the_audit(tmp_path):
    site = tmp_path / "site.json"
    site.write_text(
        json.dumps({"tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5.0}], "candidates": []}),
        encoding="utf-8",
    )

    audit = apl.build_audit(
        tmp_path / "missing", tmp_path / "none", site, ["Q8_0"], ["cli_helper"], mock=False
    )

    assert audit["ok"] is False


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = apl.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert apl.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / apl.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        apl.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        apl.main(["--mock", "--tasks", "nope"])
