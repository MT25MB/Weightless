"""Offline tests for the quant honesty verifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import verify_quant_honesty as vqh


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


def report(quant: str, *, mock: bool = False, p95: float = 776.55, tps: float = 58.62, rss_mib: int = 206) -> dict:
    return {
        "mock": mock,
        "model_path": f"student-{quant}.gguf",
        "tiers": [
            {
                "tier": "tier0_local_rig",
                "p95_latency_ms": p95,
                "tokens_per_second": tps,
                "peak_rss_bytes": rss_mib * 1024**2,
            }
        ],
    }


def test_reported_figures_skip_mock_reports(tmp_path):
    write_json(tmp_path / "real.json", report("q4_k_m"))
    write_json(tmp_path / "mock.json", report("q8_0", mock=True))
    write_json(
        tmp_path / "compare.json",
        {
            "mock": False,
            "candidates": [
                {"name": "q4_k_m", "quant": "q4_k_m", "p95_latency_ms": 10.0, "tokens_per_second": 5.0, "peak_rss_bytes": 1024}
            ],
        },
    )

    figures = vqh.reported_figures(tmp_path)

    assert len(figures) == 2
    by_kind = {figure["kind"]: figure for figure in figures}
    assert by_kind["tier"]["p95_latency_ms"] == 776.55
    assert by_kind["candidate"]["quant"] == "q4_k_m"


def test_documented_figures_read_the_readme_and_measured_site_rows(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        "The artifact reports p95 776.6 ms, 58.6 tokens per second and 206 MiB peak RSS.\n",
        encoding="utf-8",
    )
    site = write_json(
        tmp_path / "site.json",
        {
            "tiers": [
                {"tier": "measured", "measured": True, "p95_latency_ms": 1.0, "tokens_per_second": 2.0, "peak_rss_bytes": 3 * 1024**2},
                {"tier": "pending", "measured": False, "p95_latency_ms": None},
            ],
            "candidates": [],
        },
    )

    figures = vqh.documented_figures(readme, site)

    assert [item["source"] for item in figures] == ["README.md", "site:measured"]
    assert figures[0]["peak_rss_mib"] == 206


def test_documented_figure_traces_to_a_report(tmp_path):
    documented = [{"source": "README.md", "p95_latency_ms": 776.6, "tokens_per_second": 58.6, "peak_rss_mib": 206}]
    reported = [{"report": "v6.json", "quant": "q4_k_m", "p95_latency_ms": 776.55, "tokens_per_second": 58.62, "peak_rss_mib": 206}]

    result = vqh.traceability(documented, reported)

    assert result["ok"] is True
    assert result["rows"][0]["matched_reports"] == ["v6.json"]


def test_untraceable_figure_is_a_problem():
    documented = [{"source": "site:t9", "p95_latency_ms": 1234.5, "tokens_per_second": 9.9, "peak_rss_mib": 999}]

    result = vqh.traceability(documented, vqh.MOCK_REPORTED)

    assert result["ok"] is False
    assert "site:t9" in result["problems"][0]
    assert "no measured report matches" in result["problems"][0]


def test_figures_trace_without_rss_compares_latency_and_throughput():
    documented = {"p95_latency_ms": 100.0, "tokens_per_second": 50.0, "peak_rss_mib": None}
    reported = {"p95_latency_ms": 100.05, "tokens_per_second": 49.95, "peak_rss_mib": 10}

    assert vqh.figures_trace(documented, reported) is True
    assert vqh.figures_trace({**documented, "p95_latency_ms": 101.0}, reported) is False


def test_mock_verification_passes(tmp_path):
    summary = vqh.verify(
        tmp_path / "missing", tmp_path / "none", tmp_path / "r.md", tmp_path / "s.json",
        ["Q8_0"], ["cli_helper"], mock=True,
    )

    assert summary["mock"] is True
    assert summary["traceability"]["traced"] == 2
    assert summary["ok"] is True


def test_placeholder_numbers_fail_the_verification(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")
    site = write_json(
        tmp_path / "site.json",
        {"tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 5.0}], "candidates": []},
    )

    summary = vqh.verify(
        model_dir, tmp_path / "none", tmp_path / "r.md", site,
        ["Q8_0"], ["cli_helper"], mock=False,
    )

    assert summary["placeholders"]["ok"] is False
    assert summary["ok"] is False


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = vqh.main(["--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert "traceability:" in out


def test_report_is_written(tmp_path):
    output = tmp_path / "out"

    assert vqh.main(["--mock", "--output-dir", str(output)]) == 0

    payload = json.loads((output / vqh.REPORT_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["traceability"]["ok"] is True
    assert payload["placeholders"]["ok"] is True


def test_main_fails_without_artifacts(tmp_path, capsys):
    code = vqh.main(
        ["--model-dir", str(tmp_path / "missing"), "--benchmarks-dir", str(tmp_path / "none"),
         "--readme", str(tmp_path / "none.md"), "--site-data", str(tmp_path / "none.json"),
         "--output-dir", str(tmp_path / "out")]
    )

    assert code == 1
    assert "honesty verification FAILED" in capsys.readouterr().out


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        vqh.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        vqh.main(["--mock", "--tasks", "nope"])
