"""Offline tests for the benchmark/documentation drift check."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import sync_bench_docs as sbd


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_readme(path: Path, p95: str = "776.6") -> Path:
    path.write_text(
        f"The artifact reports p95 {p95} ms, 58.6 tokens per second and 206 MiB peak RSS.\n",
        encoding="utf-8",
    )
    return path


def report_payload(mock: bool = False) -> dict:
    return {
        "mock": mock,
        "tiers": [
            {
                "tier": "tier0_local_rig",
                "p95_latency_ms": 776.55,
                "tokens_per_second": 58.6,
                "peak_rss_bytes": 206 * 1024**2,
            }
        ],
    }


def site_payload(measured: bool = True, p95: float | None = 776.55) -> dict:
    return {
        "tiers": [
            {
                "tier": "tier0_local_rig",
                "measured": measured,
                "p95_latency_ms": p95,
                "tokens_per_second": 58.6,
                "peak_rss_bytes": 206 * 1024**2,
            }
        ],
        "candidates": [],
    }


def test_audit_passes_when_everything_matches(tmp_path):
    write_json(tmp_path / "reports" / "bench.json", report_payload())
    readme = write_readme(tmp_path / "README.md")
    site = write_json(tmp_path / "site.json", site_payload())

    result = sbd.audit(tmp_path / "reports", readme, site)

    assert result["ok"] is True
    assert result["readme_ok"] is True
    assert result["site_ok"] is True


def test_check_fails_on_readme_drift(tmp_path):
    write_json(tmp_path / "reports" / "bench.json", report_payload())
    readme = write_readme(tmp_path / "README.md", p95="900.0")
    site = write_json(tmp_path / "site.json", site_payload())

    code = sbd.main(
        [
            "--check",
            "--report-dir", str(tmp_path / "reports"),
            "--readme", str(readme),
            "--site-data", str(site),
        ]
    )

    assert code == 1


def test_check_fails_on_placeholder_with_metrics(tmp_path):
    write_json(tmp_path / "reports" / "bench.json", report_payload())
    readme = write_readme(tmp_path / "README.md")
    site = write_json(tmp_path / "site.json", site_payload(measured=False))

    result = sbd.audit(tmp_path / "reports", readme, site)

    assert result["ok"] is False
    assert result["placeholders"]


def test_mock_reports_are_ignored(tmp_path):
    write_json(tmp_path / "reports" / "bench.json", report_payload(mock=True))
    readme = write_readme(tmp_path / "README.md")

    result = sbd.audit(tmp_path / "reports", readme, tmp_path / "missing.json")

    assert result["report"] is None
    assert result["ok"] is True


def test_student_report_is_preferred_over_a_newer_baseline(tmp_path):
    import os

    baseline = write_json(
        tmp_path / "baseline.json", {**report_payload(), "model_path": "qwen2.5:7b"}
    )
    student = write_json(
        tmp_path / "student.json",
        {**report_payload(), "model_path": "artifacts/student-q4.gguf"},
    )
    os.utime(student, (1000, 1000))
    os.utime(baseline, (2000, 2000))

    assert sbd.latest_measured_report(tmp_path) == student


def test_report_matching_the_documented_quant_is_preferred(tmp_path):
    import os

    q8 = write_json(
        tmp_path / "q8.json", {**report_payload(), "model_path": "student-q8_0.gguf"}
    )
    q4 = write_json(
        tmp_path / "q4.json", {**report_payload(), "model_path": "student-q4_k_m.gguf"}
    )
    os.utime(q4, (1000, 1000))
    os.utime(q8, (2000, 2000))

    assert sbd.latest_measured_report(tmp_path, "q4_k_m") == q4
    assert sbd.documented_quant(
        "The latest measured artifact (the student at `Q4_K_M`) reports p95 776.6 ms."
    ) == "q4_k_m"
    assert sbd.documented_quant("No labels here.") is None


def test_dry_run_always_exits_zero(tmp_path, capsys):
    write_json(tmp_path / "reports" / "bench.json", report_payload())
    readme = write_readme(tmp_path / "README.md", p95="900.0")
    site = write_json(tmp_path / "site.json", site_payload())

    code = sbd.main(
        [
            "--dry-run",
            "--report-dir", str(tmp_path / "reports"),
            "--readme", str(readme),
            "--site-data", str(site),
        ]
    )

    assert code == 0
    assert "no files written" in capsys.readouterr().out
