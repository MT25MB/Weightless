"""Offline tests for the quant drift checker."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from scripts import check_quant_drift as cqd


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant in ("q8_0", "q4_k_m"):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / f"student.{quant}.gguf").write_bytes(f"fake-{quant}".encode())
    return root


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def benchmark(quant: str, p95: float, tps: float, *, mock: bool = False) -> dict:
    return {
        "mock": mock,
        "model_path": f"student-{quant}.gguf",
        "tiers": [
            {
                "tier": "tier0_local_rig",
                "p95_latency_ms": p95,
                "tokens_per_second": tps,
                "peak_rss_bytes": 1024,
            }
        ],
    }


def test_the_battery_is_deterministic():
    assert cqd.battery_results("cli_helper") == cqd.battery_results("cli_helper")
    for task in cqd.TASKS:
        results = cqd.battery_results(task)
        assert set(results) == {case["name"] for case in cqd.BATTERY[task]}
        for case in cqd.BATTERY[task]:
            assert results[case["name"]] == case["expected"], (task, case["name"])


def test_quant_parity_holds_for_the_deterministic_gate():
    for task in cqd.TASKS:
        entry = cqd.parity_for(task, ["Q8_0", "Q4_K_M"])
        assert entry["parity"] is True, task
        assert entry["per_quant"]["Q8_0"]["signature"] == entry["per_quant"]["Q4_K_M"]["signature"]


def test_a_flaky_gate_breaks_parity():
    calls = {"count": 0}

    def flaky(task: str, answer: str) -> str | None:
        calls["count"] += 1
        return None if calls["count"] % 2 else "flaky"

    assert cqd.parity_for("cli_helper", ["Q8_0", "Q4_K_M"], gate=flaky)["parity"] is False


def test_newest_measured_report_per_quant(tmp_path):
    old = write_json(tmp_path / "old.json", benchmark("q8_0", 100.0, 10.0))
    new = write_json(tmp_path / "new.json", benchmark("q8_0", 200.0, 20.0))
    write_json(tmp_path / "mock.json", benchmark("q8_0", 999.0, 1.0, mock=True))
    write_json(tmp_path / "q4.json", benchmark("q4_k_m", 300.0, 30.0))
    os.utime(old, (1000, 1000))
    os.utime(new, (2000, 2000))

    figures = cqd.newest_figures(tmp_path)

    assert figures["Q8_0"]["p95_latency_ms"] == 200.0
    assert figures["Q4_K_M"]["p95_latency_ms"] == 300.0


def test_cross_quant_deltas_are_informational(tmp_path):
    write_json(tmp_path / "q8.json", benchmark("q8_0", 100.0, 10.0))
    write_json(tmp_path / "q4.json", benchmark("q4_k_m", 120.0, 8.0))
    figures = cqd.newest_figures(tmp_path)

    deltas = cqd.quant_deltas(figures, ["Q8_0", "Q4_K_M"])

    assert deltas["available"] is True
    assert deltas["p95_pct"] == 20.0
    assert deltas["tokens_per_second_pct"] == -20.0
    assert cqd.quant_deltas({"Q8_0": figures["Q8_0"]}, ["Q8_0", "Q4_K_M"])["available"] is False


def test_unmeasured_rows_need_a_status_and_no_metrics(tmp_path):
    site = write_json(
        tmp_path / "site.json",
        {
            "tiers": [
                {"tier": "labelled", "measured": False, "status": "pending"},
                {"tier": "bare", "measured": False},
                {"tier": "fabricated", "measured": False, "status": "pending", "p95_latency_ms": 5.0},
            ],
            "candidates": [],
        },
    )

    result = cqd.unmeasured_rows(tmp_path / "none", site, mock=False)

    assert result["rows"] == 3
    assert result["without_status"] == ["site.json:bare"]
    assert result["with_metrics"] == ["site.json:fabricated (p95_latency_ms)"]
    assert result["ok"] is False


def test_unmeasured_entries_are_never_altered(tmp_path, capsys):
    model_dir = make_model_dir(tmp_path / "models")
    path = write_json(
        tmp_path / "benchmarks" / "bad.json",
        {
            "mock": False,
            "model_path": "student-q8_0.gguf",
            "tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5}],
        },
    )
    before = path.read_bytes()

    code = cqd.main(
        ["--model-dir", str(model_dir), "--benchmarks-dir", str(tmp_path / "benchmarks"),
         "--output-dir", str(tmp_path / "out")]
    )

    assert code == 1
    assert path.read_bytes() == before
    out = capsys.readouterr().out
    assert "with metrics: 1" in out


def test_artifacts_are_verified_with_fake_ggufs(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    drift = cqd.build_drift(model_dir, tmp_path / "none", None, ["Q8_0"], ["cli_helper"], mock=False)

    assert drift["artifacts"]["cli_helper:Q8_0"]["status"] == "verified"


def test_mock_mode_needs_no_files(capsys):
    assert cqd.main(["--mock", "--dry-run"]) == 0

    assert "[dry-run]" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = cqd.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "quant drift clean" in capsys.readouterr().out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert cqd.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / cqd.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert all(entry["parity"] for entry in payload["guardrails"].values())


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        cqd.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        cqd.main(["--mock", "--tasks", "nope"])
