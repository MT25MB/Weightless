"""Offline tests for the end-to-end pipeline orchestrator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import run_e2e_pipeline as e2e
from scripts import smoke_test_models as stm


def test_dry_run_prints_the_plan_and_writes_nothing(tmp_path, capsys):
    work = tmp_path / "work"

    code = e2e.main(["--dry-run", "--work-dir", str(work), "--mock"])

    assert code == 0
    assert not work.exists()
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "artifacts: verify 2 quant(s) x 3 task(s)" in out
    assert "smoke: 2 quant(s) x 3 task(s) via offline mock predictors" in out
    assert "bench_docs:" in out


def test_mock_run_passes_every_stage_and_writes_the_report(tmp_path):
    work = tmp_path / "work"

    code = e2e.main(["--mock", "--work-dir", str(work)])

    assert code == 0
    payload = json.loads((work / e2e.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert set(payload["stages"]) == set(e2e.STAGES)
    assert all(entry["ok"] for entry in payload["stages"].values())
    assert payload["stages"]["artifacts"]["artifacts"]["cli_helper:Q8_0"]["bytes"] == e2e.MOCK_ARTIFACT_BYTES


def test_stage_subset_runs_only_requested_stages(tmp_path):
    work = tmp_path / "work"

    assert e2e.main(["--mock", "--stages", "bench_docs", "--work-dir", str(work)]) == 0

    payload = json.loads((work / e2e.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["stages"]) == ["bench_docs"]


def test_quant_and_task_subset_is_honoured(tmp_path):
    work = tmp_path / "work"

    assert e2e.main(
        ["--mock", "--quants", "Q4_K_M", "--tasks", "cli_helper", "--stages", "artifacts,smoke",
         "--work-dir", str(work)]
    ) == 0

    payload = json.loads((work / e2e.REPORT_NAME).read_text(encoding="utf-8"))
    assert list(payload["stages"]["artifacts"]["artifacts"]) == ["cli_helper:Q4_K_M"]
    assert len(payload["stages"]["smoke"]["results"]) == 1


def test_a_guardrail_failure_makes_the_pipeline_fail(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(stm.MOCK_ANSWERS, "cli_helper", "rm -rf /")

    code = e2e.main(
        ["--mock", "--tasks", "cli_helper", "--stages", "smoke", "--work-dir", str(tmp_path / "w")]
    )

    assert code == 1
    assert "FAIL  smoke" in capsys.readouterr().out


def test_placeholder_rows_with_numbers_are_flagged():
    bad = {
        "tiers": [
            {"tier": "tier1", "measured": False, "p95_latency_ms": 123.0},
        ],
        "candidates": [],
    }

    assert e2e.sbd.placeholder_problems(bad) == ["tier1: unmeasured but has p95_latency_ms"]
    assert e2e.run_bench_docs_stage(Path("x"), Path("y"), Path("z"), mock=True)["ok"] is True


def test_unmeasured_rows_must_be_labelled():
    assert e2e.unmeasured_label_issues({"tiers": [{"tier": "a", "measured": False}]}) == []
    assert e2e.unmeasured_label_issues({"tiers": [{"tier": "a"}]}) == [
        "a: not explicitly labelled unmeasured"
    ]
    assert e2e.unmeasured_label_issues({"tiers": [{"tier": "a", "status": "pending"}]}) == []


def test_unwritable_work_dir_warns_without_failing(tmp_path, capsys):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")

    code = e2e.main(["--mock", "--work-dir", str(blocker / "work")])

    assert code == 0
    assert "warning: could not write report" in capsys.readouterr().err


def test_unknown_quant_is_rejected():
    with pytest.raises(SystemExit):
        e2e.main(["--mock", "--quants", "Q2_K"])
