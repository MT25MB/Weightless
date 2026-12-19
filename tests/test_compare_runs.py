"""Offline tests for the run comparator."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import compare_runs as cr


def snapshot(*rows: dict, collection: str = "tiers") -> dict:
    return {"status": "synced", collection: list(rows)}


def tier(name: str, measured: bool = True, **metrics) -> dict:
    return {"tier": name, "measured": measured, **metrics}


def test_measured_rows_report_numeric_deltas():
    base = snapshot(tier("tier0_local_rig", p95_latency_ms=100.0, tokens_per_second=10.0))
    candidate = snapshot(tier("tier0_local_rig", p95_latency_ms=80.0, tokens_per_second=12.5))

    entries = cr.compare(base, candidate)

    assert entries[0]["status"] == "measured"
    assert entries[0]["deltas"]["p95_latency_ms"] == -20.0
    assert entries[0]["deltas"]["tokens_per_second"] == 2.5


def test_a_row_missing_from_one_side_stays_pending():
    base = snapshot(tier("tier0_local_rig", p95_latency_ms=100.0))
    candidate = snapshot(tier("tier1_constrained_cpu", p95_latency_ms=5.0))

    entries = {entry["name"]: entry for entry in cr.compare(base, candidate)}

    assert entries["tier0_local_rig"]["status"] == "pending/unmeasured"
    assert entries["tier0_local_rig"]["note"] == "missing in candidate"
    assert entries["tier1_constrained_cpu"]["note"] == "missing in base"


def test_an_unmeasured_row_never_gets_a_delta():
    base = snapshot(tier("tier2_extreme_edge", measured=False))
    candidate = snapshot(tier("tier2_extreme_edge", p95_latency_ms=123.0))

    entries = cr.compare(base, candidate)

    assert entries[0]["status"] == "pending/unmeasured"
    assert entries[0]["deltas"] == {}
    assert entries[0]["note"] == "unmeasured on base"


def test_a_missing_metric_is_pending_in_that_cell_only():
    base = snapshot(tier("t", p95_latency_ms=10.0))
    candidate = snapshot(tier("t", p95_latency_ms=5.0, tokens_per_second=3.0))

    entry = cr.compare(base, candidate)[0]

    assert entry["status"] == "measured"
    assert entry["deltas"]["p95_latency_ms"] == -5.0
    assert entry["deltas"]["tokens_per_second"] is None


def test_candidates_are_compared_by_name_too():
    base = snapshot({"name": "student-q4", "quant": "q4_k_m", "measured": True, "verifier_pass_rate": 0.0}, collection="candidates")
    candidate = snapshot({"name": "student-q4", "quant": "q4_k_m", "measured": True, "verifier_pass_rate": 0.5}, collection="candidates")

    entry = cr.compare(base, candidate)[0]

    assert entry["name"] == "student-q4"
    assert entry["deltas"]["verifier_pass_rate"] == 0.5


def test_markdown_keeps_pending_labels_and_deltas(tmp_path):
    base = tmp_path / "base.json"
    candidate = tmp_path / "cand.json"
    base.write_text(json.dumps({"tiers": [tier("a", p95_latency_ms=10.0), tier("b", measured=False)]}), encoding="utf-8")
    candidate.write_text(json.dumps({"tiers": [tier("a", p95_latency_ms=8.0)]}), encoding="utf-8")

    out = tmp_path / "diff.md"
    assert cr.main(["--base", str(base), "--candidate", str(candidate), "--output-md", str(out)]) == 0

    text = out.read_text(encoding="utf-8")
    assert "| a | -2.0 |" in text
    assert "| b | pending/unmeasured | pending/unmeasured | pending/unmeasured | pending/unmeasured | missing in candidate |" in text


def test_a_non_object_snapshot_is_a_clean_error(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2]", encoding="utf-8")
    good = tmp_path / "good.json"
    good.write_text("{}", encoding="utf-8")

    assert cr.main(["--base", str(bad), "--candidate", str(good)]) == 1
    assert "expected a JSON object" in capsys.readouterr().err
