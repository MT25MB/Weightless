"""Offline tests for the quantization sweep runner."""

from __future__ import annotations

import json

import pytest

from scripts import run_quant_sweep as rqs
from scripts import smoke_test_models as stm


def read_sweep(directory) -> dict:
    files = sorted((directory / rqs.SWEEP_SUBDIR).glob("sweep-*.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text(encoding="utf-8"))


def test_dry_run_prints_the_plan_and_writes_nothing(tmp_path, capsys):
    bench = tmp_path / "benchmarks"

    code = rqs.main(["--dry-run", "--mock", "--benchmarks-dir", str(bench)])

    assert code == 0
    assert not bench.exists()
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "sweep: Q8_0/cli_helper -> mock gate only" in out


def test_mock_sweep_records_no_fabricated_numbers(tmp_path):
    bench = tmp_path / "benchmarks"

    code = rqs.main(
        ["--mock", "--benchmarks-dir", str(bench), "--model-dir", str(tmp_path / "missing")]
    )

    assert code == 0
    report = read_sweep(bench)
    assert report["mock"] is True
    assert report["peak_rss_bytes"] is None
    assert len(report["rows"]) == len(rqs.QUANTS) * len(rqs.TASKS)
    for row in report["rows"]:
        assert row["measured"] is False
        assert row["latency_ms"] is None
        assert row["tokens_per_second"] is None
        assert row["label"].startswith("unmeasured:")
        assert row["gate"]["passed"] is True
    assert report["summary"]["measured"] == 0
    assert report["summary"]["unmeasured"] == len(report["rows"])


def test_a_gate_failure_sets_the_exit_code(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(stm.MOCK_ANSWERS, "cli_helper", "rm -rf /")

    code = rqs.main(
        [
            "--mock",
            "--tasks", "cli_helper",
            "--benchmarks-dir", str(tmp_path / "benchmarks"),
        ]
    )

    assert code == 1
    assert "FAIL blocked_substring:rm -rf /" in capsys.readouterr().out


def test_quant_and_task_subset(tmp_path):
    bench = tmp_path / "benchmarks"

    assert rqs.main(
        ["--mock", "--quants", "Q4_K_M", "--tasks", "regex_builder",
         "--benchmarks-dir", str(bench)]
    ) == 0

    rows = read_sweep(bench)["rows"]
    assert [(row["quant"], row["task"]) for row in rows] == [("Q4_K_M", "regex_builder")]


def test_missing_live_artifacts_become_labelled_unmeasured_rows(tmp_path, capsys):
    bench = tmp_path / "benchmarks"

    code = rqs.main(
        ["--model-dir", str(tmp_path / "empty"), "--benchmarks-dir", str(bench)]
    )

    assert code == 0  # nothing ran, so nothing was disproved
    report = read_sweep(bench)
    assert report["mock"] is False
    assert report["summary"]["measured"] == 0
    assert all(row["status"] == "unmeasured" for row in report["rows"])
    assert all(row["label"].startswith("unmeasured:") for row in report["rows"])
    assert "unmeasured:" in capsys.readouterr().out


def test_write_sweep_uses_the_stamp_in_the_file_name(tmp_path):
    path = rqs.write_sweep({"ok": True}, tmp_path, stamp="20260101T000000Z")

    assert path == tmp_path / rqs.SWEEP_SUBDIR / "sweep-20260101T000000Z.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True}


def test_unknown_quant_is_rejected():
    with pytest.raises(SystemExit):
        rqs.main(["--mock", "--quants", "Q2_K"])
