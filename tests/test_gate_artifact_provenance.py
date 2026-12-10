"""Offline tests for the artifact provenance gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gate_artifact_provenance as gap


def gguf(size: int, version: int = 3) -> bytes:
    header = b"GGUF" + version.to_bytes(4, "little")
    return header + b"x" * max(0, size - len(header))


def make_model_dir(root: Path, q8_size: int = 200, q4_size: int = 100) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    (base / "q8_0").mkdir(parents=True)
    (base / "q8_0" / "student.q8_0.gguf").write_bytes(gguf(q8_size))
    (base / "q4_k_m").mkdir(parents=True)
    (base / "q4_k_m" / "student.q4_k_m.gguf").write_bytes(gguf(q4_size))
    return root


def artifacts_of(q8: int | None, q4: int | None) -> dict:
    entries = {}
    if q8 is not None:
        entries["cli_helper:Q8_0"] = {"status": "verified", "path": "q8.gguf", "bytes": q8, "sha256": "a" * 64}
    if q4 is not None:
        entries["cli_helper:Q4_K_M"] = {"status": "verified", "path": "q4.gguf", "bytes": q4, "sha256": "b" * 64}
    return entries


def test_q4_smaller_than_q8_is_parity(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    gate = gap.build_gate(model_dir, ["Q8_0", "Q4_K_M"], ["cli_helper"], mock=False)

    assert gate["ok"] is True
    assert gate["parity"]["rows"][0]["ratio"] == 0.5
    assert gate["parity"]["rows"][0]["status"] == "parity"


def test_q4_not_smaller_fails_parity(tmp_path):
    model_dir = make_model_dir(tmp_path / "models", q8_size=100, q4_size=200)

    gate = gap.build_gate(model_dir, ["Q8_0", "Q4_K_M"], ["cli_helper"], mock=False)

    assert gate["ok"] is False
    assert gate["parity"]["ok"] is False
    assert "not smaller" in gate["parity"]["problems"][0]
    assert gate["parity"]["rows"][0]["label"].startswith("unmeasured:")


def test_missing_quant_row_is_labelled_not_failed():
    parity = gap.quant_parity(artifacts_of(200, None), ["cli_helper"], ["Q8_0", "Q4_K_M"])

    assert parity["ok"] is True
    assert parity["rows"][0]["status"] == "unmeasured"
    assert parity["rows"][0]["label"].startswith("unmeasured:")


def test_parity_needs_both_quants():
    parity = gap.quant_parity(artifacts_of(200, 100), ["cli_helper"], ["Q8_0"])

    assert parity["ok"] is True
    assert parity["rows"] == []
    assert parity["label"].startswith("unmeasured:")


def test_bad_gguf_magic_is_a_provenance_problem(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    path = model_dir / "artifacts" / "student-multi-v6" / "q8_0" / "student.q8_0.gguf"
    path.write_bytes(b"not a gguf file at all")

    gate = gap.build_gate(model_dir, ["Q8_0"], ["cli_helper"], mock=False)

    assert gate["ok"] is False
    assert gate["provenance"]["ok"] is False
    assert "bad magic" in gate["provenance"]["problems"][0]


def test_shared_files_record_every_key(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    gate = gap.build_gate(
        model_dir, ["Q8_0"], ["cli_helper", "json_formatter", "regex_builder"], mock=False
    )

    row = gate["provenance"]["rows"][0]
    assert len(row["shared_by"]) == 3
    assert row["header"] == {"magic": "GGUF", "version": 3}


def test_missing_artifacts_are_labelled(tmp_path):
    gate = gap.build_gate(tmp_path / "missing", ["Q8_0"], ["cli_helper"], mock=False)

    assert gate["ok"] is False
    assert gate["unmeasured"][0]["label"].startswith("unmeasured:")


def test_mock_artifacts_are_labelled_not_verified(tmp_path):
    gate = gap.build_gate(tmp_path / "missing", ["Q8_0", "Q4_K_M"], ["cli_helper"], mock=True)

    assert gate["mock"] is True
    assert gate["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"
    assert gate["provenance"]["label"].startswith("unmeasured:")
    assert gate["ok"] is True


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = gap.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written(tmp_path):
    assert gap.main(["--mock", "--output-dir", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / gap.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        gap.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        gap.main(["--mock", "--tasks", "nope"])
