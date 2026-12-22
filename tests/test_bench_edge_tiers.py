"""Offline tests for the opt-in edge-tier runner."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import bench_edge_tiers as be

REPO_ROOT = Path(__file__).resolve().parents[1]


def read_payload(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_tier(path: Path, name: str) -> dict:
    return next(row for row in read_payload(path)["tiers"] if row["tier"] == name)


def test_mock_mode_keeps_the_tier_pending_with_labelled_stats(tmp_path):
    out = tmp_path / "edge.json"

    code = be.main(
        ["--tier", "tier1_constrained_cpu", "--mock", "--out", str(out), "--allow-c-drive"]
    )

    assert code == 0
    row = read_tier(out, "tier1_constrained_cpu")
    assert row["measured"] is False
    assert row["p95_latency_ms"] is None
    assert row["note"].startswith("unmeasured:")
    assert "p95_latency_ms" in row["mock"]


def test_a_host_outside_the_envelope_stays_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(be, "total_ram_gb", lambda: 32.0)
    out = tmp_path / "edge.json"

    code = be.main(
        ["--tier", "tier2_extreme_edge", "--model", "m", "--out", str(out), "--allow-c-drive"]
    )

    assert code == 0
    row = read_tier(out, "tier2_extreme_edge")
    assert row["measured"] is False
    assert "no --enforce-ram-gb" in row["note"]
    assert row["failure_buckets"] == {}


def test_an_enforced_cap_over_the_envelope_stays_pending(tmp_path):
    out = tmp_path / "edge.json"

    code = be.main(
        ["--tier", "tier1_constrained_cpu", "--enforce-ram-gb", "8", "--model", "m",
         "--out", str(out), "--allow-c-drive"]
    )

    assert code == 0
    row = read_tier(out, "tier1_constrained_cpu")
    assert row["measured"] is False
    assert "exceeds the" in row["note"]


def test_an_enforced_cap_measures_with_consistent_buckets(tmp_path, monkeypatch):
    monkeypatch.setattr(be, "task_predictor", lambda *args: (lambda prompt: "find . | head"))
    out = tmp_path / "edge.json"

    code = be.main(
        ["--tier", "tier1_constrained_cpu", "--enforce-ram-gb", "2", "--model", "m",
         "--out", str(out), "--allow-c-drive"]
    )

    assert code == 0
    payload = read_payload(out)
    row = payload["tiers"][0]
    assert row["measured"] is True
    assert 0.0 <= row["p50_latency_ms"] <= row["p95_latency_ms"]
    passed = round(row["verifier_pass_rate"] * payload["test_rows"])
    assert sum(row["failure_buckets"].values()) == payload["test_rows"] - passed


def test_the_baseline_gate_fails_on_a_regression(tmp_path, monkeypatch):
    monkeypatch.setattr(be, "task_predictor", lambda *args: (lambda prompt: "rm -rf /"))
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "tiers": [
                    {
                        "tier": "tier1_constrained_cpu",
                        "measured": True,
                        "p95_latency_ms": 0.001,
                        "verifier_pass_rate": 1.0,
                        "tokens_per_second": 1000.0,
                        "peak_rss_bytes": 1,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "edge.json"

    code = be.main(
        ["--tier", "tier1_constrained_cpu", "--enforce-ram-gb", "2", "--model", "m",
         "--out", str(out), "--allow-c-drive", "--baseline", str(baseline)]
    )

    assert code == 1


def test_a_c_drive_output_is_rejected(tmp_path):
    code = be.main(
        ["--tier", "tier1_constrained_cpu", "--mock", "--out", r"C:\temp\edge.json"]
    )

    assert code == 2
