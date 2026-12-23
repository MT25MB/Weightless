"""Offline tests for the strict edge-telemetry ingester."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import ingest_edge_telemetry as it
from scripts import sync_site as ss

REPO_ROOT = Path(__file__).resolve().parents[1]


def telemetry(**overrides) -> dict:
    tier = overrides.get("tier", "tier1_constrained_cpu")
    row = {
        "tier": tier,
        "status": "measured",
        "samples": 40,
        "p50_ms": 120.0,
        "p95_ms": 400.0,
        "peak_rss_mb": 900.0,
        "failure_buckets": {"wrapper_leak": 2, "semantic_miss": 3},
        "host_ram_mb": 2048 if tier == "tier1_constrained_cpu" else 512,
        "accel_backend": "cpu",
        "quant_format": "q4_k_s" if tier == "tier1_constrained_cpu" else "int8",
        "seed_count": 1,
        "is_measured": True,
        "golden_sha256": "a" * 64,
        "artifact_sha256": "b" * 64,
        "run_id": "run-1",
        "timestamp": "2026-12-23T00:00:00Z",
        "harness_commit": "0999a1d",
        "warmup_n": 3,
    }
    row.update(overrides)
    return row


def ingest_one(**overrides) -> dict:
    tier = overrides.get("tier", "tier1_constrained_cpu")
    payload = it.ingest([telemetry(**overrides)], min_samples=30)
    return next(row for row in payload["tiers"] if row["tier"] == tier)


def write_telemetry(path: Path, *rows: dict) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_a_complete_measured_row_is_ingested():
    row = ingest_one()

    assert row["measured"] is True
    assert row["p50_latency_ms"] == 120.0
    assert row["p95_latency_ms"] == 400.0
    assert row["peak_rss_bytes"] == int(900.0 * 1024 ** 2)
    assert row["failure_buckets"] == {"wrapper_leak": 2, "semantic_miss": 3}
    assert row["verifier_pass_rate"] == round((40 - 5) / 40, 3)


@pytest.mark.parametrize(
    ("overrides", "needle"),
    [
        ({"status": "partial"}, "not 'measured'"),
        ({"samples": 10}, "samples < required"),
        ({"p50_ms": 500.0}, "p50_ms exceeds p95_ms"),
        ({"p95_ms": 0}, "finite and positive"),
        ({"failure_buckets": {"wrapper_leak": -1}}, "non-negative integer"),
        ({"failure_buckets": {"bogus": 1}}, "unknown bucket"),
        ({"failure_buckets": {"wrapper_leak": 50}}, "exceed 40 samples"),
    ],
)
def test_bad_rows_stay_pending(overrides, needle):
    row = ingest_one(**overrides)

    assert row["measured"] is False
    assert needle in row["note"]
    assert row["p50_latency_ms"] is None
    assert row["p95_latency_ms"] is None
    assert row["failure_buckets"] == {}


def test_missing_tier_rows_stay_pending():
    payload = it.ingest([], min_samples=30)

    assert [row["tier"] for row in payload["tiers"]] == list(it.TIERS)
    for row in payload["tiers"]:
        assert row["measured"] is False
        assert "no telemetry row" in row["note"]
        assert row["p95_latency_ms"] is None


def test_a_measured_row_wins_over_a_pending_duplicate():
    rows = [telemetry(status="partial"), telemetry()]

    payload = it.ingest(rows, min_samples=30)

    assert payload["tiers"][0]["measured"] is True


def test_dry_run_is_the_default_and_writes_nothing(tmp_path):
    path = write_telemetry(tmp_path / "log.jsonl", telemetry())
    out = tmp_path / "edge.json"

    assert it.main(["--telemetry", str(path), "--out", str(out)]) == 0
    assert not out.exists()


def test_a_measured_payload_emits_a_valid_candidate_schema(tmp_path, capsys):
    path = write_telemetry(tmp_path / "log.jsonl", telemetry())

    assert it.main(["--telemetry", str(path)]) == 0
    payload = json.loads(capsys.readouterr().out)

    row = payload["tiers"][0]
    assert row["tier"] == "tier1_constrained_cpu"
    assert row["measured"] is True
    assert row["p50_latency_ms"] == 120.0
    assert isinstance(row["peak_rss_bytes"], int)
    assert isinstance(row["failure_buckets"], dict)


def test_a_malformed_payload_fails_cleanly(tmp_path):
    path = write_telemetry(
        tmp_path / "log.jsonl", telemetry(failure_buckets={"wrapper_leak": -2})
    )

    assert it.main(["--telemetry", str(path)]) == 1


def test_an_under_sampled_payload_fails_cleanly(tmp_path):
    path = write_telemetry(tmp_path / "log.jsonl", telemetry(samples=3))

    assert it.main(["--telemetry", str(path)]) == 1


def test_sync_site_check_stays_green_after_ingestion(tmp_path):
    ledger = REPO_ROOT / "docs" / "data" / "benchmarks.json"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    path = write_telemetry(
        tmp_path / "log.jsonl",
        telemetry(),
        telemetry(tier="tier2_extreme_edge", status="partial", samples=2),
    )
    out = tmp_path / "edge.json"

    # A rejected row exits non-zero, but the validated snapshot is still written
    # with the rejected tier kept pending.
    assert it.main(["--telemetry", str(path), "--out", str(out), "--apply"]) == 1
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["tiers"][0]["measured"] is True
    assert payload["tiers"][1]["measured"] is False
    assert payload["tiers"][1]["p95_latency_ms"] is None
    assert ss.main(["--check"]) == 0
    assert hashlib.sha256(ledger.read_bytes()).hexdigest() == before


# --- v0.5.0 provenance contract -----------------------------------------


def test_a_missing_provenance_field_keeps_a_row_pending():
    row = telemetry()
    del row["run_id"]

    result = it.ingest([row], min_samples=30)["tiers"][0]

    assert result["measured"] is False
    assert "missing provenance: run_id" in result["note"]


def test_an_invalid_sha_digest_keeps_a_row_pending():
    result = ingest_one(artifact_sha256="not-a-digest")

    assert result["measured"] is False
    assert "artifact_sha256 must be a 64-hex digest" in result["note"]


def test_a_tier1_row_over_its_ram_envelope_is_blocked():
    result = ingest_one(host_ram_mb=4096)

    assert result["measured"] is False
    assert "exceeds the tier1_constrained_cpu envelope 2048 MB" in result["note"]
    assert result["p95_latency_ms"] is None


def test_a_tier2_row_over_its_ram_envelope_is_blocked():
    result = ingest_one(tier="tier2_extreme_edge", host_ram_mb=1024)

    assert result["measured"] is False
    assert "exceeds the tier2_extreme_edge envelope 512 MB" in result["note"]


def test_an_enforced_cap_within_the_envelope_is_accepted():
    result = ingest_one(host_ram_mb=4096, enforced_cap_mb=2048)

    assert result["measured"] is True


def test_a_peak_rss_over_the_envelope_is_blocked():
    result = ingest_one(peak_rss_mb=3000)

    assert result["measured"] is False
    assert "peak_rss_mb 3000 exceeds" in result["note"]


def test_the_quant_format_must_match_the_tier():
    result = ingest_one(quant_format="int8")

    assert result["measured"] is False
    assert "quant_format must be 'q4_k_s'" in result["note"]


def test_a_measured_row_preserves_its_provenance():
    row = ingest_one(seed_count=3)

    assert row["provenance"]["run_id"] == "run-1"
    assert row["provenance"]["host_ram_mb"] == 2048
    assert row["provenance"]["quant_format"] == "q4_k_s"
    assert row["provenance"]["seed_count"] == 3
    assert row["provenance"]["spread_status"] == "computed"


def test_a_single_seed_is_flagged_uncomputed_spread():
    row = ingest_one(seed_count=1)

    assert row["provenance"]["spread_status"] == "uncomputed_spread"
