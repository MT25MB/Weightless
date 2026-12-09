"""Offline tests for the quantization/benchmark honesty auditor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import audit_quant_honesty as aqh

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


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


def honest_report() -> dict:
    return {
        "mock": False,
        "model_path": "student-q4_k_m.gguf",
        "tiers": [
            {
                "tier": "tier0_local_rig",
                "passed": True,
                "p95_latency_ms": 1.0,
                "tokens_per_second": 1.0,
                "peak_rss_bytes": 1024,
            }
        ],
    }


def test_honest_report_has_no_findings():
    result = aqh.audit_report("r.json", honest_report())

    assert result["honest"] is True
    assert result["problems"] == []
    assert result["warnings"] == []


def test_missing_label_is_a_warning_not_a_failure():
    payload = honest_report()
    del payload["mock"]

    result = aqh.audit_report("r.json", payload)

    assert result["honest"] is True
    assert result["warnings"] == ["missing explicit mock/measured label"]


def test_unmeasured_row_with_numbers_is_a_problem():
    payload = honest_report()
    payload["tiers"].append({"tier": "t1", "measured": False, "p95_latency_ms": 5.0})

    result = aqh.audit_report("r.json", payload)

    assert result["honest"] is False
    assert "t1: unmeasured but has p95_latency_ms" in result["problems"]


def test_claiming_a_pass_without_evidence_is_a_problem():
    payload = honest_report()
    payload["tiers"][0]["peak_rss_bytes"] = None

    result = aqh.audit_report("r.json", payload)

    assert "tier0_local_rig: claims pass without ['peak_rss_bytes']" in result["problems"]


def test_mock_reports_may_carry_numbers_without_evidence_checks():
    payload = {"mock": True, "tiers": [{"tier": "t0", "p95_latency_ms": 1.0}]}

    assert aqh.audit_report("m.json", payload)["honest"] is True


def test_benchmark_audit_collects_warnings(tmp_path):
    report = honest_report()
    del report["mock"]
    write_json(tmp_path / "old.json", report)
    write_json(tmp_path / "good.json", honest_report())

    result = aqh.audit_benchmarks(tmp_path, mock=False)

    assert result["ok"] is True
    assert result["total"] == 2
    assert result["honest"] == 2
    assert len(result["warnings"]) == 1


def test_mock_benchmarks_use_fixtures():
    result = aqh.audit_benchmarks(Path("unused"), mock=True)

    assert result["total"] == len(aqh.MOCK_REPORTS)
    assert result["ok"] is True


def test_task_coverage_requires_claimed_examples():
    examples = {
        "status": "sample",
        "tasks": {"cli_helper": {"cases": [{"prompt": "p", "distilled": "mkdir -p build"}]}},
    }

    coverage = aqh.task_coverage(examples, ["cli_helper", "json_formatter"])

    assert coverage["tasks"]["cli_helper"]["covered"] is True
    assert coverage["tasks"]["json_formatter"] == {"claimed": 0, "passed": 0, "covered": False}
    assert coverage["ok"] is False


def test_task_coverage_fails_when_a_claimed_answer_fails():
    examples = {
        "status": "sample",
        "tasks": {"cli_helper": {"cases": [{"prompt": "p", "distilled": "rm -rf /"}]}},
    }

    coverage = aqh.task_coverage(examples, ["cli_helper"])

    assert coverage["tasks"]["cli_helper"]["covered"] is False
    assert coverage["problems"]


def test_mock_audit_scores_every_check(tmp_path, capsys):
    code = aqh.main(["--mock", "--output-dir", str(tmp_path)])

    assert code == 0
    payload = json.loads((tmp_path / aqh.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["honesty"]["score"] == 1.0
    assert payload["honesty"]["failed"] == []
    assert "honesty score: 1.0" in capsys.readouterr().out


def test_missing_artifacts_lower_the_score(tmp_path):
    code = aqh.main(
        [
            "--model-dir", str(tmp_path / "missing"),
            "--benchmarks-dir", str(tmp_path / "none"),
            "--output-dir", str(tmp_path / "out"),
        ]
    )

    assert code == 1
    payload = json.loads((tmp_path / "out" / aqh.REPORT_NAME).read_text(encoding="utf-8"))
    assert "artifacts" in payload["honesty"]["failed"]
    assert payload["honesty"]["score"] < 1.0


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = aqh.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "coverage:" in out


def test_think_wrapped_example_is_accepted(tmp_path):
    examples = {
        "status": "sample",
        "tasks": {
            "cli_helper": {
                "cases": [
                    {"prompt": "p", "distilled": THINK_OPEN + "plan" + THINK_CLOSE + "mkdir -p build"}
                ]
            }
        },
    }
    path = write_json(tmp_path / "examples.json", examples)

    coverage = aqh.task_coverage(aqh.load_task_examples(path), ["cli_helper"])

    assert coverage["tasks"]["cli_helper"]["covered"] is True


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        aqh.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        aqh.main(["--mock", "--tasks", "nope"])
