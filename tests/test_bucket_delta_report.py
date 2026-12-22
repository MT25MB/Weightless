"""Offline tests for the read-only paired bucket-delta report."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from scripts import bucket_delta_report as bd

REPO_ROOT = Path(__file__).resolve().parents[1]


def quant(buckets: dict) -> dict:
    return {"failure_buckets": buckets, "failed": sum(buckets.values())}


def snapshot(tasks: dict, pending: dict | None = None) -> dict:
    return {"tasks": tasks, "pending_tiers": pending or {}}


def write(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_paired_deltas_are_q4_minus_q8():
    candidates = {
        "q4_k_m": quant({"wrapper_leak": 3, "semantic_miss": 1}),
        "q8_0": quant({"wrapper_leak": 1}),
    }

    rows = {row["bucket"]: row for row in bd.paired_deltas("shell_pipeline_v1", candidates)}

    assert rows["wrapper_leak"]["delta"] == 2
    assert rows["semantic_miss"]["delta"] == 1
    assert rows["schema_syntax_error"]["delta"] == 0


def test_a_missing_quant_stays_pending():
    assert bd.paired_deltas("t", {"q4_k_m": quant({"wrapper_leak": 1})}) == []


def test_the_top_three_regressions_are_ranked():
    rows = [
        {"task": "t", "bucket": "wrapper_leak", "q4_k_m": 1, "q8_0": 0, "delta": 1},
        {"task": "t", "bucket": "schema_syntax_error", "q4_k_m": 5, "q8_0": 1, "delta": 4},
        {"task": "t", "bucket": "policy_violation", "q4_k_m": 2, "q8_0": 0, "delta": 2},
        {"task": "t", "bucket": "semantic_miss", "q4_k_m": 3, "q8_0": 0, "delta": 3},
        {"task": "t", "bucket": "unchanged", "q4_k_m": 1, "q8_0": 1, "delta": 0},
    ]

    ranked = bd.rank_regressions({"t": rows})

    assert [row["bucket"] for row in ranked["t"]] == [
        "schema_syntax_error",
        "semantic_miss",
        "policy_violation",
    ]


def test_unrun_tiers_are_never_coerced():
    payload = snapshot(
        {
            "shell_pipeline_v1": {
                "q4_k_m": quant({"wrapper_leak": 1}),
                "q8_0": quant({"wrapper_leak": 1}),
            }
        },
        {
            "tier1_constrained_cpu": {
                "tier": "tier1_constrained_cpu",
                "measured": False,
                "p50_latency_ms": None,
                "p95_latency_ms": None,
            }
        },
    )

    pending = bd.pending_rows(payload)

    assert set(pending) == {"tier1_constrained_cpu", "tier2_extreme_edge"}
    for row in pending.values():
        assert row["measured"] is False
        for field, value in row.items():
            if field in {"tier", "measured", "note"}:
                continue
            assert value is None


def test_an_invalid_snapshot_is_a_clean_error(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text("[1, 2]", encoding="utf-8")

    assert bd.main(["--snapshot", str(path)]) == 1
    assert "expected a snapshot" in capsys.readouterr().err


def test_markdown_and_json_output_schemas(tmp_path, capsys):
    path = write(
        tmp_path / "snap.json",
        snapshot(
            {
                "shell_pipeline_v1": {
                    "q4_k_m": quant({"wrapper_leak": 2}),
                    "q8_0": quant({"wrapper_leak": 1}),
                }
            }
        ),
    )

    assert bd.main(["--snapshot", str(path)]) == 0
    markdown = capsys.readouterr().out
    assert markdown.startswith("| Task | Rank | Bucket |")
    assert "wrapper_leak" in markdown

    assert bd.main(["--snapshot", str(path), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"snapshot", "ranked", "pending_tiers"}
    assert payload["ranked"]["shell_pipeline_v1"][0]["delta"] == 1
    for tier in ("tier1_constrained_cpu", "tier2_extreme_edge"):
        assert payload["pending_tiers"][tier]["measured"] is False


def test_a_missing_snapshot_is_a_non_zero_exit(tmp_path, capsys):
    assert bd.main(["--snapshot", str(tmp_path / "missing.json")]) == 1
    assert "snapshot not found" in capsys.readouterr().err


def test_a_corrupt_snapshot_is_a_non_zero_exit(tmp_path, capsys):
    path = tmp_path / "corrupt.json"
    path.write_text("{not json", encoding="utf-8")

    assert bd.main(["--snapshot", str(path)]) == 1
    assert "error:" in capsys.readouterr().err


def test_the_latest_snapshot_is_resolved(tmp_path):
    older = write(tmp_path / "tier0-paired-merged-old.json", snapshot({}))
    newest = write(tmp_path / "tier0-paired-merged-new.json", snapshot({}))
    os.utime(older, (1, 1))

    assert bd.latest_snapshot(tmp_path) == newest


def test_the_report_is_deterministic_and_read_only(tmp_path, capsys):
    ledger = REPO_ROOT / "docs" / "data" / "benchmarks.json"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    path = write(
        tmp_path / "snap.json",
        snapshot(
            {
                "shell_pipeline_v1": {
                    "q4_k_m": quant({"wrapper_leak": 2}),
                    "q8_0": quant({"wrapper_leak": 1}),
                }
            }
        ),
    )

    assert bd.main(["--snapshot", str(path), "--json"]) == 0
    first = capsys.readouterr().out
    assert bd.main(["--snapshot", str(path), "--json"]) == 0
    second = capsys.readouterr().out

    assert first == second
    assert hashlib.sha256(ledger.read_bytes()).hexdigest() == before
