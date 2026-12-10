"""Offline tests for the site benchmark ledger verifier."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import verify_site_benchmark_ledger as vsl
from scripts.gate_storage_and_ledger import gitignore_problems

REPO_ROOT = Path(__file__).resolve().parents[1]


def write_js(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"window.x = {json.dumps(payload)};", encoding="utf-8")
    return path


def write_report(path: Path, **row) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    mock = bool(row.pop("mock", False))
    record = {"tier": "tier0_local_rig", **row}
    path.write_text(
        json.dumps(
            {"mock": mock, "model_path": "student-q4_k_m.gguf", "tiers": [record]}
        ),
        encoding="utf-8",
    )
    return path


def args_for(*extra: str):
    return vsl.build_parser().parse_args(list(extra))


FIGURES = [{"p95_latency_ms": 10.0, "tokens_per_second": 5.0, "peak_rss_mib": 1}]


def test_a_labelled_unmeasured_row_is_not_a_problem():
    payload = {"tiers": [{"tier": "t1", "measured": False, "status": "pending"}]}

    result = vsl.classify_rows(payload, FIGURES)

    assert result["ok"] is True
    assert result["rows"][0]["status"] == "labelled"
    assert result["by_status"] == {"labelled": 1}


def test_a_bare_row_without_a_flag_or_label_is_a_problem():
    payload = {"tiers": [{"tier": "t1"}]}

    result = vsl.classify_rows(payload, FIGURES)

    assert result["ok"] is False
    assert result["problems"] == ["tier:t1 is unlabelled"]
    # An explicit measured flag is itself a label, per the repo convention.
    flagged = vsl.classify_rows({"tiers": [{"tier": "t2", "measured": False}]}, FIGURES)
    assert flagged["rows"][0]["status"] == "labelled"


def test_an_unmeasured_row_with_metrics_is_a_problem():
    payload = {"candidates": [{"name": "q4", "measured": False, "p95_latency_ms": 5.0}]}

    result = vsl.classify_rows(payload, FIGURES)

    assert result["problems"] == ["candidate:q4 is unmeasured_with_metrics"]


def test_a_measured_row_supported_by_a_report_is_ok():
    payload = {
        "tiers": [
            {"tier": "t0", "measured": True, "p95_latency_ms": 10.0, "tokens_per_second": 5.0, "peak_rss_bytes": 1024**2}
        ]
    }

    result = vsl.classify_rows(payload, FIGURES)

    assert result["ok"] is True
    assert result["rows"][0]["supported"] is True


def test_a_measured_row_no_report_supports_is_flagged():
    payload = {
        "tiers": [
            {"tier": "t0", "measured": True, "p95_latency_ms": 999.0, "tokens_per_second": 5.0, "peak_rss_bytes": 1024**2}
        ]
    }

    result = vsl.classify_rows(payload, FIGURES)

    assert result["problems"] == ["tier:t0 is unsupported"]


def test_the_real_site_payload_is_honest(local_reports):
    payload = vsl.load_js_payload(vsl.DEFAULT_SITE_DATA)
    figures = vsl.report_figures(vsl.DEFAULT_BENCHMARKS_DIR)

    result = vsl.classify_rows(payload or {}, figures)

    assert payload is not None
    assert result["ok"] is True, result["problems"]
    assert result["by_status"].get("measured", 0) > 0


def test_mock_site_preserves_pending_labels():
    result = vsl.classify_rows(vsl.MOCK_SITE, vsl.MOCK_REPORT_FIGURES)

    assert result["ok"] is True
    labelled = [row for row in result["rows"] if row["status"] == "labelled"]
    assert {row["name"] for row in labelled} == {"tier1_constrained_cpu", "base-7b", "q4_k_m"}


def test_report_figures_read_measured_reports_only(tmp_path):
    write_report(tmp_path / "q.json", p95_latency_ms=10.0, tokens_per_second=5.0, peak_rss_bytes=1024**2)
    write_report(tmp_path / "mock.json", mock=True, p95_latency_ms=1.0, tokens_per_second=1.0, peak_rss_bytes=1)

    figures = vsl.report_figures(tmp_path)

    assert figures == [{"p95_latency_ms": 10.0, "tokens_per_second": 5.0, "peak_rss_mib": 1}]


def test_site_stage_only_checks_in_mock_mode():
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    result = vsl.sqsr.site_stage(args_for("--mock"), runner)

    assert result["ok"] is True
    assert len(calls) == 1
    assert calls[0][-1] == "--check"


def test_manifest_stage_excludes_weights():
    result = vsl.manifest_stage(args_for("--mock"))

    assert result["ok"] is True
    assert result["weights_hashed"] == 0
    assert result["excluded_weights"] >= 1


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = vsl.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    assert "[dry-run]" in capsys.readouterr().out


def test_mock_main_writes_the_report(tmp_path):
    output = tmp_path / "out"

    code = vsl.main(["--mock", "--output-dir", str(output)])

    assert code == 0
    payload = json.loads((output / vsl.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["stages"]["site_rows"]["by_status"]["labelled"] == 3


def test_gitignore_excludes_weights_and_caches():
    problems = gitignore_problems((REPO_ROOT / ".gitignore").read_text(encoding="utf-8"))

    assert problems == []


def test_unknown_quant_or_tier_is_rejected():
    with pytest.raises(SystemExit):
        vsl.main(["--mock", "--quants", "q2_k"])
    with pytest.raises(SystemExit):
        vsl.main(["--mock", "--tiers", "tier9"])
