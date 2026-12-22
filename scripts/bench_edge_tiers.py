#!/usr/bin/env python3
"""Opt-in benchmark runner for the constrained edge tiers (tier1 / tier2).

Only a run on a matching host (or under an explicit --enforce-ram-gb cap)
counts as measured; otherwise the tier row is written explicitly
pending/unmeasured with its reason and no numbers. Mock mode exercises the
wiring and keeps its fixture figures under a labelled "mock" object, never in
the measurement fields.

Usage:
    python scripts/bench_edge_tiers.py --tier tier1_constrained_cpu --mock
    python scripts/bench_edge_tiers.py --tier tier1_constrained_cpu --enforce-ram-gb 2 --model weightless-v6-q4
    python scripts/bench_edge_tiers.py --tier tier2_extreme_edge --baseline artifacts/benchmarks/edge-tiers.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import compare_runs
from scripts.eval_model import bucket_for_reason, prepare_prediction, task_predictor
from scripts.filter_data import RowValidator
from weightless.perf import current_peak_rss_bytes, percentile
from weightless.storage import drive_problems
from weightless.task_schema import load_targets_config, load_task_config

DEFAULT_TARGETS = REPO_ROOT / "configs" / "targets.yaml"
DEFAULT_TASK_CONFIG = REPO_ROOT / "configs" / "tasks" / "shell_pipeline.yaml"
DEFAULT_GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
DEFAULT_OUT = Path("artifacts") / "benchmarks" / "edge-tiers.json"
DEFAULT_ENDPOINT = "http://127.0.0.1:11434"
TIERS = ("tier1_constrained_cpu", "tier2_extreme_edge")


class MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def total_ram_gb() -> float | None:
    """Installed system RAM in GB, or None when it cannot be detected."""
    try:
        if sys.platform == "win32":
            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.ullTotalPhys / 1024**3
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / 1024**3
    except (AttributeError, OSError, ValueError):
        return None


def envelope_problem(envelope_ram_gb: float, enforce_ram_gb: float | None) -> str | None:
    """None when the run matches the tier envelope, else the honest blocker."""
    if enforce_ram_gb is not None:
        if enforce_ram_gb > envelope_ram_gb:
            return (
                f"enforced cap {enforce_ram_gb} GB exceeds the "
                f"{envelope_ram_gb} GB envelope"
            )
        return None
    host = total_ram_gb()
    if host is None:
        return "host memory could not be detected; pass --enforce-ram-gb to declare a cap"
    if host > envelope_ram_gb:
        return (
            f"host has {host:.1f} GB RAM, the envelope is {envelope_ram_gb} GB, "
            "and no --enforce-ram-gb cap was given"
        )
    return None


def measure(rows: list[dict], config, predictor) -> dict:
    """Latency percentiles, peak memory, pass rate and buckets for one tier."""
    validator = RowValidator(config, dedupe=False)
    latencies: list[float] = []
    buckets: dict[str, int] = {}
    passed = 0
    for row in rows:
        start = time.perf_counter()
        try:
            answer = predictor(row["prompt"])
        except Exception as exc:  # noqa: BLE001 - a broken run must not abort the report
            print(f"warning: predictor failed: {exc}", file=sys.stderr)
            answer = ""
        latencies.append((time.perf_counter() - start) * 1000)
        reason = validator.validate({**row, "response": prepare_prediction(answer)})
        if reason is None:
            passed += 1
        else:
            bucket = bucket_for_reason(reason)
            buckets[bucket] = buckets.get(bucket, 0) + 1
    return {
        "p50_latency_ms": percentile(latencies, 0.50),
        "p95_latency_ms": percentile(latencies, 0.95),
        "peak_rss_bytes": current_peak_rss_bytes(),
        "verifier_pass_rate": passed / len(rows) if rows else 0.0,
        "failure_buckets": buckets,
    }


def pending_row(tier: str, note: str, budgets: dict) -> dict:
    """An explicitly unmeasured tier row: no numbers, never a zero or estimate."""
    return {
        "tier": tier,
        "measured": False,
        "p50_latency_ms": None,
        "p95_latency_ms": None,
        "peak_rss_bytes": None,
        "verifier_pass_rate": None,
        "failure_buckets": {},
        "budgets": budgets,
        "note": "unmeasured: " + note,
    }


def load_rows(data: Path, config) -> list[dict]:
    parsed = [
        json.loads(line)
        for line in data.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    return [
        {
            "prompt": row["prompt"],
            "response": row.get("response", ""),
            "task_id": config.task_id,
            "teacher_model": "local",
        }
        for row in parsed
        if isinstance(row, dict) and row.get("prompt")
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Opt-in tier1/tier2 benchmark runner with explicit pending rows."
    )
    parser.add_argument(
        "--tier", action="append", choices=TIERS, required=True, help="repeatable"
    )
    parser.add_argument("--targets-config", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--task-config", type=Path, default=DEFAULT_TASK_CONFIG)
    parser.add_argument("--data", type=Path, help="test rows (default: the task's golden fixture)")
    parser.add_argument("--model", help="served model name for a real run")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true", help="exercise the wiring offline")
    parser.add_argument(
        "--enforce-ram-gb",
        type=float,
        help="explicit memory cap making this host count as the tier envelope",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--baseline", type=Path, help="snapshot to gate against")
    parser.add_argument("--allow-c-drive", action="store_true", help="permit a C: output (tests only)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    problems = drive_problems(args.out)
    if problems and not args.allow_c_drive:
        for item in problems:
            print(f"error: {item}", file=sys.stderr)
        return 2
    try:
        targets = load_targets_config(args.targets_config)
        config = load_task_config(args.task_config)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    data = args.data or DEFAULT_GOLDEN_DIR / f"{config.task_id.replace('_v1', '')}.jsonl"
    if not data.is_file():
        print(f"error: test rows not found: {data}", file=sys.stderr)
        return 1
    rows = load_rows(data, config)
    if not rows:
        print(f"error: no test rows in {data}", file=sys.stderr)
        return 1

    tier_rows = []
    for tier_name in args.tier:
        tier = targets.tiers[tier_name]
        budgets = {
            "ram_gb": tier.memory_envelope.ram_gb,
            "vram_gb": tier.memory_envelope.vram_gb,
            "storage_gb": tier.memory_envelope.storage_gb,
            "max_p95_latency_ms": tier.benchmark_thresholds.max_p95_latency_ms,
            "min_task_accuracy": tier.benchmark_thresholds.min_task_accuracy,
        }
        blocker = envelope_problem(tier.memory_envelope.ram_gb, args.enforce_ram_gb)
        if args.mock:
            answers = {row["prompt"]: row["response"] for row in rows}
            stats = measure(rows, config, lambda prompt, table=answers: table.get(prompt, ""))
            row = pending_row(tier_name, "mock fixture", budgets)
            row["mock"] = stats
            tier_rows.append(row)
            continue
        if blocker is not None:
            tier_rows.append(pending_row(tier_name, blocker, budgets))
            continue
        if not args.model:
            tier_rows.append(pending_row(tier_name, "no --model given", budgets))
            continue
        predictor = task_predictor(args.model, args.endpoint, args.seed, config)
        stats = measure(rows, config, predictor)
        tier_rows.append(
            {
                "tier": tier_name,
                "measured": True,
                "budgets": budgets,
                "note": (
                    f"enforced cap {args.enforce_ram_gb} GB"
                    if args.enforce_ram_gb is not None
                    else "host matches the envelope"
                ),
                **stats,
            }
        )

    payload = {
        "schema_version": 1,
        "generated_by": "scripts/bench_edge_tiers.py",
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mock": bool(args.mock),
        "task_id": config.task_id,
        "test_rows": len(rows),
        "tiers": tier_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for row in tier_rows:
        if row["measured"]:
            print(
                f"{row['tier']}: measured p50={row['p50_latency_ms']:.1f}ms "
                f"p95={row['p95_latency_ms']:.1f}ms pass={row['verifier_pass_rate']:.3f} "
                f"buckets={row['failure_buckets']}"
            )
        else:
            print(f"{row['tier']}: pending/unmeasured ({row['note']})")
    print(f"wrote: {args.out}")
    if args.baseline is not None:
        if not args.baseline.is_file():
            print(f"error: baseline not found: {args.baseline}", file=sys.stderr)
            return 1
        return compare_runs.main(
            ["--base", str(args.baseline), "--candidate", str(args.out), "--fail-on-regression"]
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
