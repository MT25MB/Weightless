"""Offline tests for the honesty ledger sync."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import sync_ledger_honesty as slh


def make_model_dir(root: Path, quants=("q8_0", "q4_k_m")) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant in quants:
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / f"student.{quant}.gguf").write_bytes(f"fake-{quant}".encode())
    return root


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def benchmark(quant: str) -> dict:
    return {
        "mock": False,
        "model_path": f"student-{quant}.gguf",
        "tiers": [{"tier": "tier0_local_rig", "p95_latency_ms": 1.0, "tokens_per_second": 1.0, "peak_rss_bytes": 1024}],
    }


def stored(artifacts: dict, measured: int = 0) -> dict:
    return {
        "artifacts": artifacts,
        "benchmarks": {"measured": [{"report": f"r{i}.json", "quant": "Q8_0"} for i in range(measured)]},
    }


def test_a_complete_ledger_is_honest(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    ledger = slh.build_ledger(model_dir, tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False)

    assert ledger["honesty"]["ok"] is True
    assert ledger["summary"]["artifacts_verified"] == 1
    assert ledger["ok"] is True


def test_missing_artifacts_are_honest_but_not_ok(tmp_path):
    ledger = slh.build_ledger(tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False)

    assert ledger["artifacts"]["cli_helper:Q8_0"]["label"].startswith("unmeasured:")
    assert ledger["honesty"]["ok"] is True
    assert ledger["ok"] is False


def test_mock_artifacts_are_labelled(tmp_path):
    ledger = slh.build_ledger(tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=True)

    assert ledger["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"
    assert ledger["ok"] is True


def test_gates_are_per_task():
    result = slh.guardrail_rows(["cli_helper"])

    assert set(result) == {"cli_helper"}
    assert result["cli_helper"]["ok"] is True


def test_no_stored_ledger_lists_every_row():
    change = slh.transitions(None, stored({}) | {"artifacts": {"a:Q8_0": {"status": "verified", "sha256": "b" * 64}}})

    assert change["existing"] is False
    assert change["added"] == ["a:Q8_0"]
    assert change["problems"] == []


def test_identical_ledgers_have_no_transitions():
    ledger = stored({"a:Q8_0": {"status": "verified", "sha256": "b" * 64}})

    change = slh.transitions(ledger, ledger)

    assert change["improved"] == []
    assert change["regressed"] == []
    assert change["problems"] == []


def test_unmeasured_to_verified_is_an_improvement():
    previous = stored({"a:Q8_0": {"status": "missing", "label": "unmeasured: gone"}})
    current = stored({"a:Q8_0": {"status": "verified", "sha256": "b" * 64}})

    change = slh.transitions(previous, current)

    assert change["improved"] == ["a:Q8_0"]
    assert change["regressed"] == []
    assert change["problems"] == []


def test_verified_to_unmeasured_is_an_evidence_regression():
    previous = stored({"a:Q8_0": {"status": "verified", "sha256": "b" * 64}})
    current = stored({"a:Q8_0": {"status": "missing", "label": "unmeasured: gone"}})

    change = slh.transitions(previous, current)

    assert change["regressed"] == ["a:Q8_0"]
    assert change["problems"] == ["a:Q8_0: artifact evidence regressed"]


def test_shrinking_measured_benchmarks_is_a_problem():
    change = slh.transitions(stored({}, measured=2), stored({}, measured=1))

    assert change["problems"] == ["measured benchmark entries shrank: 2 -> 1"]


def test_dishonest_data_is_never_written(tmp_path, capsys):
    bad = tmp_path / "benchmarks"
    write_json(
        bad / "bad.json",
        {
            "mock": False,
            "model_path": "student-q8_0.gguf",
            "tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5}],
        },
    )
    output = tmp_path / "out"

    code = slh.main(
        ["--model-dir", str(tmp_path / "missing"), "--benchmarks-dir", str(bad), "--output-dir", str(output)]
    )

    assert code == 1
    assert not (output / slh.LEDGER_NAME).exists()
    assert "refusing to write" in capsys.readouterr().out


def test_evidence_regression_blocks_the_write(tmp_path, capsys):
    model_dir = make_model_dir(tmp_path / "models", quants=("q4_k_m",))
    output = tmp_path / "out"
    write_json(
        output / slh.LEDGER_NAME,
        stored({"cli_helper:Q8_0": {"status": "verified", "sha256": "b" * 64}}, measured=0),
    )

    code = slh.main(
        ["--model-dir", str(model_dir), "--benchmarks-dir", str(tmp_path / "none"),
         "--quants", "Q8_0", "--tasks", "cli_helper", "--output-dir", str(output)]
    )

    assert code == 1
    out = capsys.readouterr().out
    assert "REGRESSION cli_helper:Q8_0: artifact evidence regressed" in out
    assert "refusing to write" in out


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = slh.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_an_honest_ledger_is_written_and_then_matches(tmp_path, capsys):
    model_dir = make_model_dir(tmp_path / "models")
    output = tmp_path / "out"
    args = [
        "--model-dir", str(model_dir), "--benchmarks-dir", str(tmp_path / "none"),
        "--quants", "Q8_0", "--tasks", "cli_helper", "--output-dir", str(output),
    ]

    assert slh.main(args) == 0
    assert (output / slh.LEDGER_NAME).is_file()
    assert slh.main(args) == 0
    assert "0 improved, 0 regressed" in capsys.readouterr().out


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        slh.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        slh.main(["--mock", "--tasks", "nope"])
