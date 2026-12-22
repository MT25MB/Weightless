#!/usr/bin/env python3
"""Read-only paired bucket-delta report for the consolidated tier0 snapshot.

For each task it computes ``q4_k_m - q8_0`` per failure bucket (a positive
delta means the quantized model regressed against the q8_0 reference), ranks
the top 3 regression drivers, and prints the unrun tiers strictly as
pending/unmeasured. It writes nothing: artifacts/benchmarks/ and
docs/data/benchmarks.js are only read.

Usage:
    python scripts/bucket_delta_report.py
    python scripts/bucket_delta_report.py --snapshot artifacts/benchmarks/tier0-paired-merged.json --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BUCKETS = (
    "wrapper_leak",
    "schema_syntax_error",
    "policy_violation",
    "semantic_miss",
)
QUANTS = ("q4_k_m", "q8_0")
PENDING_TIERS = ("tier1_constrained_cpu", "tier2_extreme_edge")
DEFAULT_SNAPSHOT_DIR = Path("artifacts") / "benchmarks"
DEFAULT_SNAPSHOT_GLOB = "tier0-paired-merged*.json"
TOP_N = 3


def latest_snapshot(directory: Path = DEFAULT_SNAPSHOT_DIR) -> Path:
    """The newest consolidated tier0 snapshot, or the newest JSON fallback."""
    for pattern in (DEFAULT_SNAPSHOT_GLOB, "*.json"):
        matches = sorted(
            directory.glob(pattern),
            key=lambda path: (path.stat().st_mtime, path.name),
            reverse=True,
        )
        if matches:
            return matches[0]
    raise FileNotFoundError(f"no snapshot JSON under {directory}")


def load_snapshot(path: Path) -> dict:
    """A snapshot with a tasks mapping; anything else is a clean error."""
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), dict):
        raise TypeError(f"{path}: expected a snapshot with a tasks mapping")
    return payload


def paired_deltas(task: str, candidates: dict) -> list[dict]:
    """q4_k_m - q8_0 per bucket; empty when a quant is missing (stays pending)."""
    if not all(isinstance(candidates.get(quant), dict) for quant in QUANTS):
        return []
    q4 = candidates["q4_k_m"].get("failure_buckets") or {}
    q8 = candidates["q8_0"].get("failure_buckets") or {}
    return [
        {
            "task": task,
            "bucket": bucket,
            "q4_k_m": q4.get(bucket, 0),
            "q8_0": q8.get(bucket, 0),
            "delta": q4.get(bucket, 0) - q8.get(bucket, 0),
        }
        for bucket in BUCKETS
    ]


def rank_regressions(
    rows_by_task: dict[str, list[dict]], top_n: int = TOP_N
) -> dict[str, list[dict]]:
    """The worst positive deltas per task (quantized worse than q8_0)."""
    return {
        task: sorted(
            (row for row in rows if row["delta"] > 0),
            key=lambda row: (-row["delta"], row["bucket"]),
        )[:top_n]
        for task, rows in rows_by_task.items()
    }


def pending_rows(payload: dict) -> dict[str, dict]:
    """Unrun tiers stay explicit: never a zero, never an estimate."""
    recorded = payload.get("pending_tiers") or {}
    rows = {}
    for name in PENDING_TIERS:
        row = recorded.get(name)
        if isinstance(row, dict):
            rows[name] = row
        else:
            rows[name] = {"tier": name, "measured": False, "note": "not in snapshot"}
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only paired q4_k_m/q8_0 bucket-delta report."
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        help="snapshot JSON (default: the latest consolidated tier0 snapshot)",
    )
    parser.add_argument(
        "--format", choices=("markdown", "json"), default="markdown"
    )
    parser.add_argument("--json", action="store_true", help="alias for --format json")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    snapshot = args.snapshot
    if snapshot is None:
        try:
            snapshot = latest_snapshot()
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    if not snapshot.is_file():
        print(f"error: snapshot not found: {snapshot}", file=sys.stderr)
        return 1
    try:
        payload = load_snapshot(snapshot)
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    rows_by_task = {
        task: paired_deltas(task, candidates)
        for task, candidates in sorted(payload["tasks"].items())
        if isinstance(candidates, dict)
    }
    ranked = rank_regressions(rows_by_task)
    pending = pending_rows(payload)
    if args.json or args.format == "json":
        print(
            json.dumps(
                {"snapshot": str(snapshot), "ranked": ranked, "pending_tiers": pending},
                indent=2,
            )
        )
        return 0
    print("| Task | Rank | Bucket | q4_k_m | q8_0 | Delta |")
    print("| --- | ---: | --- | ---: | ---: | ---: |")
    for task, drivers in ranked.items():
        if not drivers:
            print(f"| {task} | - | no positive regression driver | 0 | 0 | 0 |")
            continue
        for rank, driver in enumerate(drivers, 1):
            print(
                f"| {task} | {rank} | {driver['bucket']} | {driver['q4_k_m']} | "
                f"{driver['q8_0']} | {driver['delta']:+d} |"
            )
    for tier, row in pending.items():
        note = row.get("note") or "measured" if row.get("measured") else row.get("note") or "no metrics"
        print(f"| {tier} | - | pending/unmeasured ({note}) | - | - | - |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
