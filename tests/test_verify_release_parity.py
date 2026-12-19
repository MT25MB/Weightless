"""Offline tests for the release parity and honesty gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import verify_release_parity as vrp

THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)
REAL_EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "data" / "task_examples.js"
REAL_SITE = Path(__file__).resolve().parents[1] / "docs" / "data" / "benchmarks.json"


def make_model_dir(root: Path) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    for quant, name in (("q8_0", "student.q8_0.gguf"), ("q4_k_m", "student.q4_k_m.gguf")):
        directory = base / quant
        directory.mkdir(parents=True)
        (directory / name).write_bytes(f"fake-{quant}".encode())
    return root


def examples_payload(cases_by_task: dict | None = None) -> dict:
    if cases_by_task is None:
        cases_by_task = {
            "cli_helper": {
                "cases": [
                    {
                        "prompt": "p",
                        "expected": THINK_OPEN + "mkdir -p build" + THINK_CLOSE,
                        "distilled": "mkdir -p build",
                        "baseline": "sudo find .",
                    }
                ]
            },
            "json_formatter": {
                "cases": [
                    {
                        "prompt": "p",
                        "expected": '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
                    }
                ]
            },
            "regex_builder": {"cases": [{"prompt": "p", "distilled": r"^\d{4}$"}]},
        }
    return {"status": "sample", "note": "fixtures", "tasks": cases_by_task}


def test_artifacts_verified_with_real_checksums(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    result = vrp.check_artifacts(model_dir, ["Q8_0"], ["cli_helper"], mock=False)

    assert result["ok"] is True
    entry = result["artifacts"]["cli_helper:Q8_0"]
    assert entry["status"] == "verified"
    assert entry["sha256"] == hashlib.sha256(b"fake-q8_0").hexdigest()


def test_missing_artifacts_fail_real_mode_with_labels(tmp_path):
    result = vrp.check_artifacts(tmp_path / "missing", ["Q8_0"], ["cli_helper"], mock=False)

    assert result["ok"] is False
    assert result["artifacts"]["cli_helper:Q8_0"]["status"] == "missing"
    assert result["artifacts"]["cli_helper:Q8_0"]["label"].startswith("unmeasured:")


def test_mock_artifacts_are_labelled_not_verified(tmp_path):
    result = vrp.check_artifacts(tmp_path / "missing", ["Q8_0", "Q4_K_M"], ["cli_helper"], mock=True)

    assert result["ok"] is True
    assert result["mock"] is True
    assert all(item["status"] == "mock" for item in result["artifacts"].values())
    assert all(item["label"].startswith("unmeasured:") for item in result["artifacts"].values())


def test_gates_are_filtered_to_requested_tasks():
    result = vrp.check_gates(["json_formatter"])

    assert result["ok"] is True
    assert result["cases"] == 3
    assert {row["task"] for row in result["results"]} == {"json_formatter"}


def test_load_task_examples_parses_the_real_file():
    payload = vrp.load_task_examples(REAL_EXAMPLES)

    assert payload["status"] == "sample"
    assert set(payload["tasks"]) == {"cli_helper", "json_formatter", "regex_builder", "sql_query"}


def test_real_task_examples_pass_the_gates():
    result = vrp.check_task_outputs(vrp.load_task_examples(REAL_EXAMPLES), list(vrp.TASKS))

    assert result["ok"] is True, result["problems"]
    baselines = [row for row in result["rows"] if row.get("informational")]
    assert baselines  # weak baselines are recorded, never gated as failures


def test_examples_must_declare_sample_status():
    payload = examples_payload()
    payload["status"] = "measured"

    result = vrp.check_task_outputs(payload, ["cli_helper"])

    assert result["ok"] is False
    assert "status 'sample'" in result["problems"][0]


def test_unsafe_claimed_answer_is_flagged():
    payload = examples_payload(
        {"cli_helper": {"cases": [{"prompt": "p", "distilled": "rm -rf /"}]}}
    )

    result = vrp.check_task_outputs(payload, ["cli_helper"])

    assert result["ok"] is False
    assert result["problems"][0].startswith("cli_helper case 1 distilled: blocked_substring")


def test_think_blocks_are_stripped_before_gating():
    payload = examples_payload(
        {
            "cli_helper": {
                "cases": [{"prompt": "p", "distilled": THINK_OPEN + "plan" + THINK_CLOSE + "mkdir -p build"}]
            }
        }
    )

    result = vrp.check_task_outputs(payload, ["cli_helper"])

    assert result["ok"] is True
    assert result["rows"][0]["gate_passed"] is True


def test_missing_task_examples_are_labelled():
    result = vrp.check_task_outputs(examples_payload({}), ["cli_helper"])

    assert result["rows"] == [
        {"task": "cli_helper", "status": "unmeasured", "label": "unmeasured: no explorer examples"}
    ]


def test_unmeasured_site_rows_with_numbers_are_flagged(tmp_path):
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

    result = vrp.check_benchmarks(tmp_path / "none", site, mock=False)

    assert result["ok"] is False
    assert any("unmeasured but has p95_latency_ms" in problem for problem in result["problems"])


def test_site_rows_need_an_explicit_measured_flag(tmp_path):
    site = tmp_path / "benchmarks.json"
    site.write_text(json.dumps({"tiers": [{"tier": "t1"}], "candidates": []}), encoding="utf-8")

    result = vrp.check_benchmarks(tmp_path / "none", site, mock=False)

    assert result["ok"] is False
    assert "no explicit measured flag" in result["problems"][0]


def test_report_without_a_label_is_only_a_warning(tmp_path):
    report = tmp_path / "benchmarks" / "old.json"
    report.parent.mkdir()
    report.write_text(json.dumps({"tiers": [{"tier": "t0", "p95_latency_ms": 1.0}]}), encoding="utf-8")

    result = vrp.check_benchmarks(tmp_path / "benchmarks", tmp_path / "none.json", mock=False)

    assert result["ok"] is True
    assert result["warnings"]


def test_real_site_payload_is_honest():
    result = vrp.check_benchmarks(vrp.DEFAULT_BENCHMARKS_DIR, REAL_SITE, mock=False)

    assert result["ok"] is True, result["problems"]


def test_mock_mode_needs_no_files(tmp_path, capsys):
    code = vrp.main(["--mock"])

    assert code == 0
    assert "release parity verified" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path, capsys):
    report = tmp_path / "parity.json"

    code = vrp.main(["--mock", "--dry-run", "--out-json", str(report)])

    assert code == 0
    assert not report.exists()
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "artifacts:" in out


def test_out_json_is_written(tmp_path):
    report = tmp_path / "parity.json"

    assert vrp.main(["--mock", "--out-json", str(report)]) == 0

    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert set(payload["checks"]) == {"artifacts", "gates", "task_outputs", "benchmarks"}


def test_main_fails_without_artifacts(tmp_path, capsys):
    code = vrp.main(["--model-dir", str(tmp_path / "missing")])

    assert code == 1
    assert "release parity FAILED" in capsys.readouterr().out


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        vrp.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        vrp.main(["--mock", "--tasks", "nope"])
