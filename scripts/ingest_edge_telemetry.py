#!/usr/bin/env python3
"""Ingest local edge-tier runtime telemetry under a strict opt-in contract.

A telemetry row is promoted to a measured ledger row ONLY when all of these
hold; every other row is preserved as explicit pending/unmeasured with its
reason, never coerced to 0 or an estimate:

  * status is exactly "measured"
  * samples >= --min-samples
  * p50_ms / p95_ms / peak_rss_mb are finite positive numbers with p50 <= p95
  * failure_buckets uses known names with non-negative integer counts that sum
    to at most the sample count

The output snapshot keeps the ledger's tier schema, so sync_site.py --check
stays green (this file is never one of its sources).

Usage:
    python scripts/ingest_edge_telemetry.py --telemetry edge-log.jsonl
    python scripts/ingest_edge_telemetry.py --telemetry edge-log.jsonl --min-samples 30 --dry-run
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

TIERS = ("tier1_constrained_cpu", "tier2_extreme_edge")
BUCKETS = (
    "wrapper_leak",
    "schema_syntax_error",
    "policy_violation",
    "semantic_miss",
)
METRIC_FIELDS = ("p50_ms", "p95_ms", "peak_rss_mb")
DEFAULT_OUT = Path("local_outputs") / "edge_snapshots" / "edge-telemetry.json"
# v0.5.0 provenance contract: a row is measurable only with all of these.
PROVENANCE_FIELDS = (
    "host_ram_mb",
    "accel_backend",
    "quant_format",
    "seed_count",
    "is_measured",
    "golden_sha256",
    "artifact_sha256",
    "run_id",
    "timestamp",
    "harness_commit",
    "warmup_n",
)
RAM_ENVELOPE_MB = {"tier1_constrained_cpu": 2048, "tier2_extreme_edge": 512}
TIER_QUANT = {"tier1_constrained_cpu": "q4_k_s", "tier2_extreme_edge": "int8"}
ACCEL_BACKENDS = ("cpu", "npu")
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")
COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")


class TelemetryError(ValueError):
    """Raised when a telemetry row is not a usable record."""


def load_telemetry(path: Path) -> list[dict]:
    """Rows from a JSON object ({"rows": [...]}) or a JSONL file."""
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
        if isinstance(payload, dict):
            rows = payload.get("rows") or payload.get("tiers") or [payload]
        elif isinstance(payload, list):
            rows = payload
        else:
            raise TelemetryError(f"{path}: expected rows")
    if not all(isinstance(row, dict) for row in rows):
        raise TelemetryError(f"{path}: every telemetry row must be an object")
    return rows


def provenance_problems(row: dict, tier: str) -> list[str]:
    """The v0.5.0 provenance contract: typed fields, capped by the tier envelope."""
    problems = [
        f"missing provenance: {field}"
        for field in PROVENANCE_FIELDS
        if field not in row
    ]
    envelope = RAM_ENVELOPE_MB[tier]
    if "host_ram_mb" in row:
        host = row.get("host_ram_mb")
        enforced = row.get("enforced_cap_mb")
        if (
            isinstance(host, bool)
            or not isinstance(host, (int, float))
            or not math.isfinite(host)
            or host <= 0
        ):
            problems.append(f"host_ram_mb must be a positive number, got {host!r}")
        elif host > envelope and not (
            isinstance(enforced, (int, float))
            and not isinstance(enforced, bool)
            and 0 < enforced <= envelope
        ):
            problems.append(
                f"host_ram_mb {host:g} exceeds the {tier} envelope {envelope} MB"
            )
    backend = row.get("accel_backend")
    if "accel_backend" in row and backend not in ACCEL_BACKENDS:
        problems.append(
            f"accel_backend must be one of {list(ACCEL_BACKENDS)}, got {backend!r}"
        )
    quant = row.get("quant_format")
    if "quant_format" in row and quant != TIER_QUANT[tier]:
        problems.append(
            f"quant_format must be {TIER_QUANT[tier]!r} for {tier}, got {quant!r}"
        )
    seed_count = row.get("seed_count")
    if "seed_count" in row and (
        isinstance(seed_count, bool)
        or not isinstance(seed_count, int)
        or seed_count < 1
    ):
        problems.append("seed_count must be a positive integer")
    if "is_measured" in row and row.get("is_measured") is not True:
        problems.append("is_measured must be true")
    for field in ("golden_sha256", "artifact_sha256"):
        value = row.get(field)
        if field in row and (
            not isinstance(value, str) or not HEX64_RE.match(value)
        ):
            problems.append(f"{field} must be a 64-hex digest")
    run_id = row.get("run_id")
    if "run_id" in row and (not isinstance(run_id, str) or not run_id.strip()):
        problems.append("run_id must be a non-empty string")
    timestamp = row.get("timestamp")
    if "timestamp" in row and (
        not isinstance(timestamp, str) or not ISO_UTC_RE.match(timestamp)
    ):
        problems.append("timestamp must be an ISO-8601 UTC string")
    commit = row.get("harness_commit")
    if "harness_commit" in row and (
        not isinstance(commit, str) or not COMMIT_RE.match(commit)
    ):
        problems.append("harness_commit must be a 7-40 hex commit")
    warmup = row.get("warmup_n")
    if "warmup_n" in row and (
        isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0
    ):
        problems.append("warmup_n must be a non-negative integer")
    peak = row.get("peak_rss_mb")
    if (
        isinstance(peak, (int, float))
        and not isinstance(peak, bool)
        and peak > envelope
    ):
        problems.append(
            f"peak_rss_mb {peak:g} exceeds the {tier} envelope {envelope} MB"
        )
    return problems


def row_problems(row: dict, *, min_samples: int) -> list[str]:
    """Why a row may not be promoted; empty means it is a valid measurement."""
    problems = []
    tier = row.get("tier")
    if tier not in TIERS:
        problems.append(f"unknown tier {tier!r}")
    else:
        problems.extend(provenance_problems(row, tier))
    if row.get("status") != "measured":
        problems.append(f"status is {row.get('status')!r}, not 'measured'")
    samples = row.get("samples")
    if isinstance(samples, bool) or not isinstance(samples, int):
        problems.append("samples must be an integer")
        samples = 0
    elif samples < min_samples:
        problems.append(f"{samples} samples < required {min_samples}")
    values = {}
    for field in METRIC_FIELDS:
        value = row.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f"{field} must be a number")
        elif not math.isfinite(value) or value <= 0:
            problems.append(f"{field} must be finite and positive, got {value!r}")
        else:
            values[field] = float(value)
    if len(values) == 3 and values["p50_ms"] > values["p95_ms"]:
        problems.append("p50_ms exceeds p95_ms")
    buckets = row.get("failure_buckets")
    if not isinstance(buckets, dict):
        problems.append("failure_buckets must be an object")
        buckets = {}
    for name, count in buckets.items():
        if name not in BUCKETS:
            problems.append(f"unknown bucket {name!r}")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            problems.append(f"{name} must be a non-negative integer, got {count!r}")
    total_failures = sum(
        value for value in buckets.values() if isinstance(value, int) and not isinstance(value, bool)
    )
    if isinstance(samples, int) and total_failures > samples:
        problems.append(f"{total_failures} bucketed failures exceed {samples} samples")
    return problems


def pending_row(tier: str, note: str) -> dict:
    """An explicitly unmeasured row: no zero, no estimate, no bucket numbers."""
    return {
        "tier": tier if tier in TIERS else "tier1_constrained_cpu",
        "measured": False,
        "p50_latency_ms": None,
        "p95_latency_ms": None,
        "peak_rss_bytes": None,
        "peak_rss_human": None,
        "verifier_pass_rate": None,
        "failure_buckets": {},
        "note": "unmeasured: " + note,
    }


def measured_row(row: dict) -> dict:
    """A promoted row in the ledger's tier schema."""
    peak = round(float(row["peak_rss_mb"]) * 1024 ** 2)
    buckets = {
        name: count
        for name, count in (row.get("failure_buckets") or {}).items()
        if isinstance(count, int) and not isinstance(count, bool)
    }
    samples = row["samples"]
    return {
        "tier": row["tier"],
        "measured": True,
        "p50_latency_ms": float(row["p50_ms"]),
        "p95_latency_ms": float(row["p95_ms"]),
        "peak_rss_bytes": peak,
        "peak_rss_human": f"{peak / 1024 ** 2:.1f} MiB",
        "verifier_pass_rate": round((samples - sum(buckets.values())) / samples, 3),
        "failure_buckets": buckets,
        "provenance": {
            **{field: row.get(field) for field in PROVENANCE_FIELDS},
            "spread_status": (
                "computed"
                if isinstance(row.get("seed_count"), int)
                and not isinstance(row.get("seed_count"), bool)
                and row["seed_count"] >= 3
                else "uncomputed_spread"
            ),
        },
        "note": f"measured from {samples} samples",
    }


def ingest(rows: list[dict], *, min_samples: int) -> dict:
    """One row per tier: promoted only when it passes every guard, else pending."""
    by_tier: dict[str, dict] = {}
    for row in rows:
        tier = row.get("tier")
        if tier not in TIERS:
            continue
        problems = row_problems(row, min_samples=min_samples)
        if problems:
            entry = pending_row(tier, "; ".join(problems))
        else:
            entry = measured_row(row)
        previous = by_tier.get(tier)
        if previous is None or (entry["measured"] and not previous["measured"]):
            by_tier[tier] = entry
    tiers = [
        by_tier.get(tier) or pending_row(tier, "no telemetry row")
        for tier in TIERS
    ]
    return {
        "schema_version": 1,
        "generated_by": "scripts/ingest_edge_telemetry.py",
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "min_samples": min_samples,
        "tiers": tiers,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest edge-tier telemetry under a strict measured-only contract."
    )
    parser.add_argument(
        "--telemetry",
        "--input",
        dest="telemetry",
        required=True,
        type=Path,
        help="JSON or JSONL telemetry",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--min-samples", type=int, default=30)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print only (default)")
    mode.add_argument(
        "--apply",
        "--execute",
        dest="apply",
        action="store_true",
        help="write the validated snapshot under local_outputs\\edge_snapshots\\",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.min_samples < 1:
        parser.error("--min-samples must be >= 1")
    if not args.telemetry.is_file():
        parser.error(f"telemetry not found: {args.telemetry}")
    try:
        rows = load_telemetry(args.telemetry)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    payload = ingest(rows, min_samples=args.min_samples)
    text = json.dumps(payload, indent=2) + "\n"
    rejected = sum(
        1
        for row in rows
        if row.get("tier") in TIERS and row_problems(row, min_samples=args.min_samples)
    )
    if not args.apply:
        print(text, end="")
        print(
            f"[dry-run] no snapshot written (would write {args.out}); rejected rows: {rejected}",
            file=sys.stderr,
        )
        return 1 if rejected else 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    for row in payload["tiers"]:
        if row["measured"]:
            print(f"{row['tier']}: measured p50={row['p50_latency_ms']}ms p95={row['p95_latency_ms']}ms")
        else:
            print(f"{row['tier']}: pending/unmeasured ({row['note']})")
    print(f"wrote: {args.out} (rejected rows: {rejected})")
    return 1 if rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())
