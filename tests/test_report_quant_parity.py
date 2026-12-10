"""Offline tests for the quant parity report runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import report_quant_parity as rqp


def gguf(size: int) -> bytes:
    header = b"GGUF" + (3).to_bytes(4, "little")
    return header + b"x" * max(0, size - len(header))


def make_model_dir(root: Path, q8: int = 200, q4: int = 100) -> Path:
    base = root / "artifacts" / "student-multi-v6"
    (base / "q8_0").mkdir(parents=True)
    (base / "q8_0" / "student.q8_0.gguf").write_bytes(gguf(q8))
    (base / "q4_k_m").mkdir(parents=True)
    (base / "q4_k_m" / "student.q4_k_m.gguf").write_bytes(gguf(q4))
    return root


def write_report(path: Path, quant: str, p95: float, tps: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "mock": False,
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
        ),
        encoding="utf-8",
    )
    return path


def test_compression_rows_are_reported(tmp_path):
    model_dir = make_model_dir(tmp_path / "models")

    report = rqp.build_report(model_dir, tmp_path / "none", ["Q8_0", "Q4_K_M"], ["cli_helper"], mock=False)

    row = report["compression"]["rows"][0]
    assert row["q8_bytes"] == 200
    assert row["q4_bytes"] == 100
    assert row["ratio"] == 0.5
    assert row["status"] == "parity"
    assert report["ok"] is True


def test_a_missing_quant_is_a_gap(tmp_path):
    base = tmp_path / "models" / "artifacts" / "student-multi-v6" / "q8_0"
    base.mkdir(parents=True)
    (base / "student.q8_0.gguf").write_bytes(gguf(200))

    report = rqp.build_report(tmp_path / "models", tmp_path / "none", ["Q8_0", "Q4_K_M"], ["cli_helper"], mock=False)

    assert report["summary"]["gaps"] == 1
    assert report["ok"] is False


def test_figures_and_deltas_come_from_the_newest_reports(tmp_path):
    write_report(tmp_path / "benchmarks" / "q8.json", "q8_0", 100.0, 10.0)
    write_report(tmp_path / "benchmarks" / "q4.json", "q4_k_m", 120.0, 8.0)

    report = rqp.build_report(tmp_path / "missing", tmp_path / "benchmarks", ["Q8_0", "Q4_K_M"], ["cli_helper"], mock=False)

    assert report["benchmarks"]["figures"]["Q8_0"]["p95_latency_ms"] == 100.0
    assert report["benchmarks"]["deltas"]["p95_pct"] == 20.0


def test_markdown_has_tables_and_labels(tmp_path):
    report = rqp.build_report(tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False)

    markdown = rqp.render_markdown(report)

    assert "| Task | Q8_0 bytes | Q4_K_M bytes | Q4/Q8 | Status |" in markdown
    assert "| Quant | p95 (ms) | Tokens/s | Peak RSS (MiB) | Report |" in markdown
    assert "unmeasured: no measured benchmark entry for Q8_0" in markdown


def test_markdown_reports_honesty_problems(tmp_path):
    site = tmp_path / "site.json"
    site.write_text(
        json.dumps({"tiers": [{"tier": "t1", "measured": False, "p95_latency_ms": 1.0}], "candidates": []}),
        encoding="utf-8",
    )

    report = rqp.build_report(tmp_path / "missing", tmp_path / "none", ["Q8_0"], ["cli_helper"], mock=False)
    report["benchmarks"]["placeholder_problems"] = ["t1: unmeasured but has p95_latency_ms"]

    markdown = rqp.render_markdown(report)
    assert "## Honesty problems" in markdown
    assert "- t1: unmeasured but has p95_latency_ms" in markdown


def test_dry_run_writes_nothing(tmp_path, capsys):
    code = rqp.main(["--mock", "--dry-run", "--output-dir", str(tmp_path)])

    assert code == 0
    assert not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "# Quant parity report" in out
    assert "[dry-run]" in out


def test_real_mode_writes_json_and_markdown(tmp_path):
    output = tmp_path / "out"

    assert rqp.main(["--mock", "--output-dir", str(output)]) == 0

    assert (output / rqp.JSON_NAME).is_file()
    assert (output / rqp.MD_NAME).is_file()
    payload = json.loads((output / rqp.JSON_NAME).read_text(encoding="utf-8"))
    assert payload["mock"] is True
    assert payload["ok"] is True


def test_unknown_quant_or_task_is_rejected():
    with pytest.raises(SystemExit):
        rqp.main(["--mock", "--quants", "Q2_K"])
    with pytest.raises(SystemExit):
        rqp.main(["--mock", "--tasks", "nope"])
