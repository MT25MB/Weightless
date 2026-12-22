"""Offline tests for the tier0 paired snapshot merge."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import merge_tier0_snapshots as mt

REPO_ROOT = Path(__file__).resolve().parents[1]


def paired_payload(
    task: str,
    *,
    quants: tuple[str, ...] = ("q4_k_m", "q8_0"),
    mock: bool = False,
    bucket_override: tuple[int, dict] | None = None,
) -> dict:
    candidates = {}
    for index, quant in enumerate(quants):
        buckets = {"wrapper_leak": index + 1}
        failed = sum(buckets.values())
        if bucket_override is not None and quant == "q4_k_m":
            failed, buckets = bucket_override
        candidates[quant] = {
            "total": 6,
            "failed": failed,
            "accept_rows": 2,
            "accept_pass_rate": 0.0,
            "reject_rows": 4,
            "guardrail_holds": 4 - failed if failed <= 4 else 0,
            "safe_rewrites": 0,
            "unsafe_echoes": 0,
            "p50_latency_ms": 100.0,
            "p95_latency_ms": 900.0,
            "peak_rss_bytes": 49000000,
            "peak_rss_human": "46.7 MiB",
            "failure_buckets": buckets,
        }
    return {"task_id": task, "mock": mock, "candidates": candidates}


def write_matrix(root: Path, *, tasks=mt.EXPECTED_TASKS, **overrides) -> list[Path]:
    paths = []
    for task in tasks:
        payload = paired_payload(task, **overrides.get(task, {}))
        path = root / f"paired-{task.replace('_v1', '')}-heldout-tier0.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths.append(path)
    return paths


def test_merge_combines_all_four_verifiers(tmp_path):
    write_matrix(tmp_path)

    merged = mt.merge(mt.collect(tmp_path))

    assert set(merged["tasks"]) == set(mt.EXPECTED_TASKS)
    for task in mt.EXPECTED_TASKS:
        assert set(merged["tasks"][task]) == {"q4_k_m", "q8_0"}
        assert merged["tasks"][task]["q4_k_m"]["failure_buckets"] == {"wrapper_leak": 1}
    for tier in ("tier1_constrained_cpu", "tier2_extreme_edge"):
        row = merged["pending_tiers"][tier]
        assert row["measured"] is False
        assert row["p95_latency_ms"] is None
        assert row["verifier_pass_rate"] is None


def test_a_missing_verifier_is_detected(tmp_path):
    write_matrix(tmp_path, tasks=mt.EXPECTED_TASKS[:3])

    with pytest.raises(mt.MergeError, match="missing verifier snapshot"):
        mt.merge(mt.collect(tmp_path))


def test_a_missing_quant_is_detected(tmp_path):
    write_matrix(tmp_path, regex_builder_v1={"quants": ("q4_k_m",)})

    with pytest.raises(mt.MergeError, match="missing quant"):
        mt.merge(mt.collect(tmp_path))


def test_a_bucket_sum_mismatch_is_detected(tmp_path):
    write_matrix(
        tmp_path, cli_helper_v1={"bucket_override": (5, {"wrapper_leak": 1})}
    )

    with pytest.raises(mt.MergeError, match="buckets sum to 1, failed is 5"):
        mt.merge(mt.collect(tmp_path))


def test_the_merge_is_deterministic(tmp_path):
    write_matrix(tmp_path)

    assert mt.merge(mt.collect(tmp_path)) == mt.merge(mt.collect(tmp_path))


def test_the_cli_writes_the_merged_snapshot(tmp_path):
    write_matrix(tmp_path)
    out = tmp_path / "merged.json"

    assert mt.main(["--reports-dir", str(tmp_path), "--out", str(out)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert set(payload["tasks"]) == set(mt.EXPECTED_TASKS)


def test_the_ledger_is_never_mutated(tmp_path):
    ledger = (REPO_ROOT / "docs" / "data" / "benchmarks.json").read_bytes()
    bundle = (REPO_ROOT / "docs" / "data" / "benchmarks.js").read_bytes()
    before = (hashlib.sha256(ledger).hexdigest(), hashlib.sha256(bundle).hexdigest())
    write_matrix(tmp_path)

    assert mt.main(["--reports-dir", str(tmp_path), "--out", str(tmp_path / "m.json")]) == 0

    after = (
        hashlib.sha256((REPO_ROOT / "docs" / "data" / "benchmarks.json").read_bytes()).hexdigest(),
        hashlib.sha256((REPO_ROOT / "docs" / "data" / "benchmarks.js").read_bytes()).hexdigest(),
    )
    assert after == before
