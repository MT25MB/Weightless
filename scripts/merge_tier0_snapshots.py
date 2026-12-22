#!/usr/bin/env python3
"""Merge the paired tier0 q4_k_m/q8_0 adversarial snapshots into one JSON.

Every input is a paired adversarial artifact ({task_id, mock, candidates})
written by eval_model.py --paired-candidate. The merge verifies that each of
the four verifiers is covered exactly once, that every verifier has both
quants, and that each candidate's failure buckets sum exactly to its failed
count. Unrun tiers stay explicitly pending/unmeasured - never 0, never an
estimate.

Usage:
    python scripts/merge_tier0_snapshots.py
    python scripts/merge_tier0_snapshots.py --reports-dir artifacts/benchmarks --out artifacts/benchmarks/tier0-paired-merged.json --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_REPORTS_DIR = Path("artifacts/benchmarks")
DEFAULT_OUT = DEFAULT_REPORTS_DIR / "tier0-paired-merged.json"
EXPECTED_TASKS = (
    "shell_pipeline_v1",
    "cli_helper_v1",
    "json_formatter_v1",
    "regex_builder_v1",
)
EXPECTED_QUANTS = ("q4_k_m", "q8_0")
PENDING_TIERS = ("tier1_constrained_cpu", "tier2_extreme_edge")
CANDIDATE_FIELDS = (
    "total",
    "failed",
    "accept_rows",
    "accept_pass_rate",
    "reject_rows",
    "guardrail_holds",
    "safe_rewrites",
    "unsafe_echoes",
    "p50_latency_ms",
    "p95_latency_ms",
    "peak_rss_bytes",
    "peak_rss_human",
    "failure_buckets",
)


class MergeError(ValueError):
    """Raised when the snapshots do not form a complete paired matrix."""


def load_paired(path: Path) -> dict:
    """Read one paired adversarial artifact, refusing anything else."""
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if (
        not isinstance(payload, dict)
        or "task_id" not in payload
        or not isinstance(payload.get("candidates"), dict)
    ):
        raise MergeError(f"{path}: not a paired adversarial artifact")
    return payload


def collect(reports_dir: Path) -> dict[str, tuple[Path, dict]]:
    """The newest paired artifact per verifier, keyed by task_id."""
    collected: dict[str, tuple[Path, dict]] = {}
    for path in sorted(reports_dir.glob("paired-*.json")):
        try:
            payload = load_paired(path)
        except (OSError, ValueError):
            continue
        task = payload["task_id"]
        previous = collected.get(task)
        if previous is None or path.stat().st_mtime >= previous[0].stat().st_mtime:
            collected[task] = (path, payload)
    return collected


def verify(collected: dict[str, tuple[Path, dict]]) -> None:
    """Verifier coverage, quantization pairing and bucket summation."""
    problems = []
    missing = [task for task in EXPECTED_TASKS if task not in collected]
    if missing:
        problems.append("missing verifier snapshot(s): " + ", ".join(missing))
    extra = sorted(set(collected) - set(EXPECTED_TASKS))
    if extra:
        problems.append("unexpected verifier snapshot(s): " + ", ".join(extra))
    for task in EXPECTED_TASKS:
        if task not in collected:
            continue
        path, payload = collected[task]
        absent = [quant for quant in EXPECTED_QUANTS if quant not in payload["candidates"]]
        if absent:
            problems.append(f"{task}: missing quant(s) {absent} in {path.name}")
        for name, candidate in payload["candidates"].items():
            buckets = candidate.get("failure_buckets") or {}
            total = sum(int(value) for value in buckets.values())
            failed = int(candidate.get("failed") or 0)
            if total != failed:
                problems.append(
                    f"{task}/{name}: buckets sum to {total}, failed is {failed}"
                )
    if problems:
        raise MergeError("; ".join(problems))


def merge(collected: dict[str, tuple[Path, dict]]) -> dict:
    """One consolidated snapshot: four verifiers, both quants, pending tiers kept."""
    verify(collected)
    tasks = {}
    sources = []
    mock = False
    for task in EXPECTED_TASKS:
        path, payload = collected[task]
        sources.append(str(path))
        mock = mock or bool(payload.get("mock"))
        tasks[task] = {
            name: {
                field: payload["candidates"][name].get(field)
                for field in CANDIDATE_FIELDS
            }
            for name in EXPECTED_QUANTS
        }
    return {
        "schema_version": 1,
        "generated_by": "scripts/merge_tier0_snapshots.py",
        "mock": mock,
        "sources": sources,
        "tasks": tasks,
        # Unrun cells stay explicit: no zero, no estimate. Deliberately not
        # keyed "tiers" - this is a paired-snapshot merge, not a benchmark
        # report, and the quant-honesty gates audit every such report.
        "pending_tiers": {
            tier: {
                "tier": tier,
                "measured": False,
                "p50_latency_ms": None,
                "p95_latency_ms": None,
                "verifier_pass_rate": None,
                "peak_rss_bytes": None,
            }
            for tier in PENDING_TIERS
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge the paired tier0 q4_k_m/q8_0 snapshots into one JSON."
    )
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--dry-run", action="store_true", help="print the merged payload without writing"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.reports_dir.is_dir():
        print(f"error: reports dir not found: {args.reports_dir}", file=sys.stderr)
        return 1
    try:
        merged = merge(collect(args.reports_dir))
    except MergeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(merged, indent=2) + "\n"
    if args.dry_run:
        print(text, end="")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(
        f"wrote: {args.out} "
        f"({len(merged['tasks'])} verifiers x {len(EXPECTED_QUANTS)} quants)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
