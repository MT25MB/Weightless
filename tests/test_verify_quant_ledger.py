"""Offline tests for the quant ledger schema verifier."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from scripts import verify_quant_ledger as vql


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant, name in (("q8_0", "student.q8_0.gguf"), ("q4_k_m", "student.q4_k_m.gguf")):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / name).write_bytes(f"fake-{quant}".encode())
    return root


def valid_ledger(tmp_path: Path) -> dict:
    model_dir = make_model_dir(tmp_path / "models")
    return vql.build_ledger(
        model_dir, tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False
    )


def test_a_fresh_ledger_matches_the_schema(tmp_path):
    ledger = valid_ledger(tmp_path)

    assert vql.validate_ledger(ledger) == []
    assert ledger["artifacts"]["cli_helper:Q8_0"]["status"] == "verified"


def test_a_missing_top_level_field_is_flagged(tmp_path):
    ledger = valid_ledger(tmp_path)
    del ledger["unmeasured"]

    assert "missing top-level field unmeasured" in vql.validate_ledger(ledger)


def test_a_wrong_schema_version_is_flagged(tmp_path):
    ledger = valid_ledger(tmp_path)
    ledger["schema_version"] = 0

    assert any("schema_version" in problem for problem in vql.validate_ledger(ledger))


def test_artifact_row_problems(tmp_path):
    ledger = valid_ledger(tmp_path)
    ledger["artifacts"] = {
        "a:Q8_0": {"status": "weird"},
        "b:Q8_0": {"status": "verified", "bytes": 0, "sha256": "short"},
        "c:Q8_0": {"status": "missing"},
        "d:Q8_0": {"status": "mock", "label": "unmeasured: mock", "bytes": 10},
    }

    problems = vql.validate_ledger(ledger)

    assert any("a:Q8_0: unknown status" in p for p in problems)
    assert any("b:Q8_0: verified without a positive byte size" in p for p in problems)
    assert any("b:Q8_0: verified without a 64-hex SHA-256" in p for p in problems)
    assert any("c:Q8_0: unmeasured row without a label" in p for p in problems)
    assert any("d:Q8_0: unmeasured row carries numbers" in p for p in problems)


def test_gate_row_problems(tmp_path):
    ledger = valid_ledger(tmp_path)
    ledger["gates"] = {
        "cli_helper": {"cases": 3, "passed": 5, "ok": "yes"},
        "regex_builder": {"cases": -1, "passed": 0, "ok": True},
    }

    problems = vql.validate_ledger(ledger)

    assert any("gate cli_helper: ok must be bool" in p for p in problems)
    assert any("gate cli_helper: passed exceeds cases" in p for p in problems)
    assert any("gate regex_builder: cases must be a non-negative int" in p for p in problems)


def test_benchmark_row_problems(tmp_path):
    ledger = valid_ledger(tmp_path)
    ledger["benchmarks"]["measured"] = [
        {"report": "r.json", "quant": "Q8_0", "p95_latency_ms": None, "tokens_per_second": 1.0},
        {"report": "s.json", "quant": "Q4_K_M", "p95_latency_ms": 1.0, "tokens_per_second": 1.0},
    ]

    problems = vql.validate_ledger(ledger)

    assert any("benchmark r.json: missing p95_latency_ms" in p for p in problems)
    assert any("benchmark s.json: quant 'Q4_K_M' not requested" in p for p in problems)


def test_unmeasured_entry_problems(tmp_path):
    ledger = valid_ledger(tmp_path)
    ledger["unmeasured"] = [{"label": "unmeasured: no row"}, {"row": "x", "label": "oops"}]

    problems = vql.validate_ledger(ledger)

    assert any("unmeasured entry without a row" in p for p in problems)
    assert any("unmeasured entry x: bad label" in p for p in problems)


def test_the_ok_flag_must_match_the_sections(tmp_path):
    ledger = valid_ledger(tmp_path)
    ledger["ok"] = not ledger["ok"]

    assert any(problem.startswith("ok:") for problem in vql.validate_ledger(ledger))


def test_a_stored_ledger_with_an_old_version_is_incompatible(tmp_path):
    stored = valid_ledger(tmp_path)
    stored["schema_version"] = 0

    result = vql.verify_stored(stored)

    assert result["existing"] is True
    assert result["compatible"] is False
    assert result["problems"][0].startswith("stored schema_version")


def test_no_stored_ledger_is_not_a_problem():
    assert vql.verify_stored(None) == {"existing": False, "compatible": None, "problems": []}


def test_a_stored_valid_ledger_is_compatible(tmp_path):
    stored = valid_ledger(tmp_path)

    result = vql.verify_stored(stored)

    assert result == {"existing": True, "compatible": True, "problems": []}


def test_mock_ledger_is_valid_and_labelled(tmp_path):
    ledger = vql.build_ledger(
        tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True
    )

    assert vql.validate_ledger(ledger) == []
    assert ledger["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"
    assert ledger["artifacts"]["cli_helper:Q8_0"]["label"].startswith("unmeasured:")


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = vql.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_write_then_reverify_round_trips(tmp_path, capsys):
    model_dir = make_model_dir(tmp_path / "models")
    output = tmp_path / "out"
    args = [
        "--model-dir", str(model_dir), "--benchmarks-dir", str(tmp_path / "none"),
        "--quants", "Q8_0", "--tasks", "cli_helper", "--output-dir", str(output),
    ]

    assert vql.main(args) == 0
    assert (output / vql.LEDGER_NAME).is_file()
    assert vql.main(args) == 0
    out = capsys.readouterr().out
    assert "stored ledger: compatible=True, 0 problem(s)" in out


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        vql.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        vql.main(["--mock", "--tasks", "nope"])
