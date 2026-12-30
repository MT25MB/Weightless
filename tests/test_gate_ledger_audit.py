"""Offline tests for the ledger audit gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import gate_ledger_audit as gla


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


def benchmark_report(path: Path, quant: str = "q8_0") -> Path:
    return write_json(
        path,
        {
            "mock": False,
            "model_path": f"student-{quant}.gguf",
            "tiers": [
                {
                    "tier": "tier0_local_rig",
                    "p95_latency_ms": 1.0,
                    "tokens_per_second": 1.0,
                    "peak_rss_bytes": 1024,
                }
            ],
        },
    )


def test_full_ledger_is_clean(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    bench = tmp_path / "benchmarks"
    benchmark_report(bench / "q8.json")

    ledger = gla.build_ledger(
        model_dir, bench, tmp_path / "none.json", ["Q8_0"], list(gla.TASKS), mock=False
    )

    assert ledger["ok"] is True
    assert ledger["coverage"]["labels"] == [
        {"row": "task:identity", "label": "unmeasured: task identity configured but not audited"}
    ]
    assert ledger["provenance"]["ok"] is True
    assert all(row["rederived"] for row in ledger["provenance"]["rows"])


def test_missing_artifacts_are_labelled(tmp_path):
    ledger = gla.build_ledger(
        tmp_path / "missing", tmp_path / "none", tmp_path / "none.json",
        ["Q8_0"], ["cli_helper"], mock=False,
    )

    assert ledger["ok"] is False
    assert ledger["artifacts"]["cli_helper:Q8_0"]["label"].startswith("unmeasured:")


def test_mock_artifacts_are_labelled_not_verified(tmp_path):
    ledger = gla.build_ledger(
        tmp_path / "missing", tmp_path / "none", tmp_path / "none.json",
        ["Q8_0"], ["cli_helper"], mock=True,
    )

    assert ledger["mock"] is True
    assert ledger["artifacts"]["cli_helper:Q8_0"]["status"] == "mock"
    assert ledger["ok"] is True


def test_coverage_labels_configured_but_unaudited_tasks():
    result = gla.coverage(
        {"cli_helper": "cli_helper_v1", "regex_builder": "regex_builder_v1"},
        ["cli_helper"],
        {"cli_helper:Q8_0": {"status": "verified"}},
        ["Q8_0"],
        {"measured": []},
    )

    assert result["ok"] is True
    assert result["labels"] == [
        {"row": "task:regex_builder", "label": "unmeasured: task regex_builder configured but not audited"}
    ]


def test_coverage_fails_on_missing_artifact_rows_and_unbacked_benchmarks():
    result = gla.coverage(
        {"cli_helper": "cli_helper_v1"},
        ["cli_helper"],
        {},
        ["Q8_0"],
        {"measured": [{"quant": "Q8_0"}]},
    )

    assert result["ok"] is False
    assert "cli_helper:Q8_0 missing from artifacts" in result["problems"]
    assert "Q8_0: measured benchmarks without a verified artifact" in result["problems"]


def test_provenance_reproduces_recorded_checksums_and_figures(tmp_path):
    gguf = tmp_path / "student.gguf"
    gguf.write_bytes(b"weights")
    report = benchmark_report(tmp_path / "benchmarks" / "q8.json")
    artifacts = {
        "cli_helper:Q8_0": {
            "status": "verified",
            "path": str(gguf),
            "sha256": hashlib.sha256(b"weights").hexdigest(),
        }
    }
    benchmarks = {
        "measured": [
            {
                "report": str(report),
                "quant": "Q8_0",
                "p95_latency_ms": 1.0,
                "tokens_per_second": 1.0,
                "peak_rss_bytes": 1024,
            }
        ]
    }

    assert gla.provenance(artifacts, benchmarks)["ok"] is True


def test_provenance_catches_a_tampered_figure(tmp_path):
    report = benchmark_report(tmp_path / "benchmarks" / "q8.json")
    benchmarks = {
        "measured": [
            {
                "report": str(report),
                "quant": "Q8_0",
                "p95_latency_ms": 999.0,
                "tokens_per_second": 1.0,
                "peak_rss_bytes": 1024,
            }
        ]
    }

    result = gla.provenance({}, benchmarks)

    assert result["ok"] is False
    assert "recorded figures differ" in result["problems"][0]


def test_provenance_catches_a_tampered_checksum(tmp_path):
    gguf = tmp_path / "student.gguf"
    gguf.write_bytes(b"weights")
    artifacts = {
        "cli_helper:Q8_0": {"status": "verified", "path": str(gguf), "sha256": "0" * 64}
    }

    result = gla.provenance(artifacts, {"measured": []})

    assert result["ok"] is False
    assert result["problems"] == ["cli_helper:Q8_0: sha256 does not reproduce"]


def test_provenance_catches_a_missing_report(tmp_path):
    result = gla.provenance(
        {}, {"measured": [{"report": str(tmp_path / "gone.json"), "quant": "Q8_0"}]}
    )

    assert result["ok"] is False
    assert "report recorded but missing" in result["problems"][0]


def test_gates_are_per_task():
    result = gla.guardrail_rows(["json_formatter"])

    assert set(result) == {"json_formatter"}
    assert result["json_formatter"]["ok"] is True


def test_placeholder_numbers_fail_the_audit(tmp_path):
    site = write_json(
        tmp_path / "site.json",
        {"tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5.0}], "candidates": []},
    )

    ledger = gla.build_ledger(
        tmp_path / "missing", tmp_path / "none", site, ["Q8_0"], ["cli_helper"], mock=False
    )

    assert ledger["ok"] is False
    assert ledger["placeholders"]["ok"] is False


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = gla.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert gla.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / gla.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True
    assert set(payload) >= {"artifacts", "gates", "coverage", "provenance", "placeholders"}


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        gla.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        gla.main(["--mock", "--tasks", "nope"])
