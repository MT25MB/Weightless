"""Offline tests for the unified parity gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import run_parity_gate as rpg


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant, name in (("q8_0", "student.q8_0.gguf"), ("q4_k_m", "student.q4_k_m.gguf")):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / name).write_bytes(f"fake-{quant}".encode())
    return root


def artifacts_of(*statuses: str) -> dict:
    return {
        f"cli_helper:{quant}": {"status": status}
        for quant, status in zip(("Q8_0", "Q4_K_M"), statuses, strict=False)
    }


def test_parity_requires_every_requested_quant():
    rows = rpg.parity_rows(
        artifacts_of("verified", "verified"), ["Q8_0", "Q4_K_M"], ["cli_helper"]
    )

    assert rows[0]["complete"] is True
    assert rows[0]["present"] == 2
    assert rows[0]["label"] is None


def test_missing_quant_is_labelled_not_guessed():
    rows = rpg.parity_rows(
        artifacts_of("verified", "missing"), ["Q8_0", "Q4_K_M"], ["cli_helper"]
    )

    assert rows[0]["complete"] is False
    assert rows[0]["label"] == "unmeasured: cli_helper lacks Q4_K_M artifact(s)"
    assert rows[0]["quants"] == {"Q8_0": "verified", "Q4_K_M": "missing"}


def test_mock_status_counts_as_present():
    rows = rpg.parity_rows(artifacts_of("mock", "mock"), ["Q8_0", "Q4_K_M"], ["cli_helper"])

    assert rows[0]["complete"] is True


def test_mock_run_passes_every_section(capsys):
    code = rpg.main(["--mock"])

    assert code == 0
    out = capsys.readouterr().out
    assert "PASS  artifacts" in out
    assert "PASS  parity" in out
    assert "PASS  gates" in out
    assert "PASS  benchmarks" in out
    assert "parity verified" in out


def test_missing_artifacts_fail_the_gate(tmp_path, capsys):
    code = rpg.main(
        [
            "--model-dir", str(tmp_path / "missing"),
            "--benchmarks-dir", str(tmp_path / "bench"),
        ]
    )

    assert code == 1
    out = capsys.readouterr().out
    assert "FAIL  artifacts" in out
    assert "FAIL  parity" in out
    assert "parity gate FAILED" in out


def test_task_subset_limits_parity_rows(tmp_path):
    report = tmp_path / "gate.json"

    assert rpg.main(
        ["--mock", "--tasks", "regex_builder", "--quants", "Q8_0", "--out-json", str(report)]
    ) == 0

    payload = json.loads(report.read_text(encoding="utf-8"))
    assert [row["task"] for row in payload["checks"]["parity"]["rows"]] == ["regex_builder"]
    assert payload["checks"]["parity"]["rows"][0]["quants"] == {"Q8_0": "mock"}


def test_benchmark_placeholder_numbers_fail_the_gate(tmp_path, capsys):
    site = tmp_path / "benchmarks.json"
    site.write_text(
        json.dumps(
            {
                "tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5.0}],
                "candidates": [],
            }
        ),
        encoding="utf-8",
    )

    code = rpg.main(
        [
            "--model-dir", str(tmp_path / "missing"),
            "--benchmarks-dir", str(tmp_path / "bench"),
            "--site-data", str(site),
        ]
    )

    assert code == 1
    assert "FAIL  benchmarks" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path, capsys):
    report = tmp_path / "gate.json"

    code = rpg.main(["--mock", "--dry-run", "--out-json", str(report)])

    assert code == 0
    assert not report.exists()
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "parity: every task needs all of Q8_0,Q4_K_M" in out


def test_out_json_is_written(tmp_path):
    report = tmp_path / "gate.json"

    assert rpg.main(["--mock", "--out-json", str(report)]) == 0

    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert set(payload["checks"]) == {"artifacts", "parity", "gates", "benchmarks"}


def test_real_artifacts_pass_with_fake_ggufs(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    report = tmp_path / "gate.json"

    code = rpg.main(
        [
            "--model-dir", str(model_dir),
            "--benchmarks-dir", str(tmp_path / "bench"),
            "--out-json", str(report),
        ]
    )

    assert code == 0
    payload = json.loads(report.read_text(encoding="utf-8"))
    verified = [
        item
        for item in payload["checks"]["artifacts"]["artifacts"].values()
        if item["status"] == "verified"
    ]
    assert len(verified) == 10


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        rpg.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        rpg.main(["--mock", "--tasks", "nope"])
