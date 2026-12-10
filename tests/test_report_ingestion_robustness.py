"""Report ingestion must ignore malformed rows instead of crashing."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.build_release_manifest import collect_benchmarks
from scripts.check_quant_drift import newest_figures
from scripts.gate_artifact_honesty import measured_reports
from scripts.gate_ledger_audit import provenance
from scripts.sync_artifact_integrity import newest_report_fingerprints


def write_report(root: Path, tiers) -> Path:
    path = root / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"mock": False, "model_path": "student-q4_k_m.gguf", "tiers": tiers}
        ),
        encoding="utf-8",
    )
    return path


def test_a_non_object_tier_row_is_ignored(tmp_path):
    write_report(tmp_path, [1])

    assert newest_report_fingerprints(tmp_path) == {}
    assert collect_benchmarks(tmp_path) == []
    assert newest_figures(tmp_path) == {}
    assert measured_reports(tmp_path) == []


def test_a_tiers_mapping_is_ignored(tmp_path):
    write_report(tmp_path, {"tier": "tier0_local_rig"})

    assert newest_report_fingerprints(tmp_path) == {}
    assert collect_benchmarks(tmp_path) == []
    assert newest_figures(tmp_path) == {}
    assert measured_reports(tmp_path) == []


def test_the_ledger_provenance_audit_survives_a_bad_tier_row(tmp_path):
    path = write_report(tmp_path, [1])
    benchmarks = {
        "measured": [
            {
                "report": str(path),
                "p95_latency_ms": 5.0,
                "tokens_per_second": 1.0,
                "peak_rss_bytes": 1024,
            }
        ]
    }

    result = provenance({}, benchmarks)

    assert result["ok"] is False
    assert result["rows"] == [{"source": path.name, "kind": "benchmark", "rederived": False}]


def test_a_valid_report_is_still_read(tmp_path):
    write_report(
        tmp_path,
        [
            {
                "tier": "tier0_local_rig",
                "artifact_bytes": 1024,
                "p95_latency_ms": 5.0,
                "tokens_per_second": 1.0,
                "peak_rss_bytes": 2048,
            }
        ],
    )

    assert "Q4_K_M" in newest_report_fingerprints(tmp_path)
    assert collect_benchmarks(tmp_path)
    assert "Q4_K_M" in newest_figures(tmp_path)
    assert measured_reports(tmp_path)
