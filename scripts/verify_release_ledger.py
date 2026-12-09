#!/usr/bin/env python3
"""Verify the release ledger against the current artifacts and benchmarks.

Builds the current ledger (artifacts, per-task gate status, measured
benchmark entries) and, when a previous ledger exists, verifies it has not
drifted:

* an artifact row that disappeared or whose SHA-256 changed is a failure,
* a measured benchmark entry that disappeared is a failure,
* new rows and unmeasured-to-verified transitions are reported as
  improvements, never silently dropped,
* unmeasured rows stay explicitly labelled and never gain numbers.

The ledger is compact and written under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/verify_release_ledger.py --dry-run
    python scripts/verify_release_ledger.py --mock --dry-run
    python scripts/verify_release_ledger.py --quants Q4_K_M --tasks cli_helper
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.publish_bench_ledger import collect_benchmarks
from scripts.sync_quant_audit import guardrail_rows
from scripts.verify_release_parity import check_artifacts
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\release-ledger")
LEDGER_NAME = "release-ledger.json"


def build_ledger(
    model_dir: Path, benchmarks_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    guardrails = guardrail_rows(tasks)
    benchmarks = collect_benchmarks(benchmarks_dir, quants, mock=mock)
    unmeasured = [
        {"row": key, "label": entry["label"]}
        for key, entry in artifacts["artifacts"].items()
        if entry.get("label")
    ]
    ok = (
        artifacts["ok"]
        and all(entry["ok"] for entry in guardrails.values())
        and not benchmarks["placeholder_problems"]
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/verify_release_ledger.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "guardrails": guardrails,
        "benchmarks": benchmarks,
        "unmeasured": unmeasured,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "tasks_ok": sum(1 for entry in guardrails.values() if entry["ok"]),
            "tasks_total": len(guardrails),
            "measured_benchmarks": len(benchmarks["measured"]),
            "mock_reports": len(benchmarks["mock_reports"]),
            "unmeasured_labels": len(unmeasured),
        },
        "ok": ok,
    }


def read_ledger(path: Path | None) -> dict | None:
    if path is None or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def fingerprints(ledger: dict) -> dict[str, str]:
    return {
        key: f"{entry['status']}:{entry.get('sha256') or entry.get('label') or ''}"
        for key, entry in ledger.get("artifacts", {}).items()
    }


def benchmark_reports(ledger: dict) -> set[str]:
    return {str(entry["report"]) for entry in ledger.get("benchmarks", {}).get("measured", [])}


def verify_against(previous: dict | None, current: dict) -> dict:
    """Drift between a stored ledger and the freshly built one."""
    if not previous:
        return {
            "existing": False,
            "ok": True,
            "problems": [],
            "added": sorted(fingerprints(current)),
            "removed": [],
            "changed": [],
            "improved": [],
            "benchmark_regressions": [],
        }
    before, after = fingerprints(previous), fingerprints(current)
    shared = set(before) & set(after)
    removed = sorted(set(before) - set(after))
    added = sorted(set(after) - set(before))
    changed = sorted(
        key
        for key in shared
        if before[key] != after[key]
        and before[key].startswith("verified")
        and after[key].startswith("verified")
    )
    improved = sorted(
        key
        for key in shared
        if before[key].startswith("missing") and after[key].startswith("verified")
    )
    benchmark_regressions = sorted(benchmark_reports(previous) - benchmark_reports(current))
    problems = (
        [f"artifact removed: {key}" for key in removed]
        + [f"artifact changed: {key}" for key in changed]
        + [f"benchmark entry disappeared: {name}" for name in benchmark_regressions]
    )
    return {
        "existing": True,
        "ok": not problems,
        "problems": problems,
        "added": added,
        "removed": removed,
        "changed": changed,
        "improved": improved,
        "benchmark_regressions": benchmark_regressions,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify the release ledger for drift and honesty."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--ledger", type=Path, help="previous ledger to verify")
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    quants = [item.strip() for item in args.quants.split(",") if item.strip()]
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in quants if item not in QUANTS] + [
        item for item in tasks if item not in TASKS
    ]
    if unknown:
        parser.error(f"unknown quant or task: {unknown}")

    ledger_path = args.ledger or (None if args.mock else args.output_dir / LEDGER_NAME)
    current = build_ledger(
        args.model_dir, args.benchmarks_dir, quants, tasks, mock=args.mock
    )
    freshness = verify_against(read_ledger(ledger_path), current)
    summary = current["summary"]
    print(
        f"{summary['artifacts_verified']}/{summary['artifacts_total']} artifacts verified | "
        f"{summary['tasks_ok']}/{summary['tasks_total']} guardrails ok | "
        f"{summary['measured_benchmarks']} measured benchmark(s), "
        f"{summary['unmeasured_labels']} unmeasured label(s)"
    )
    for item in current["unmeasured"][:5]:
        print(f"  {item['row']}: {item['label']}")
    if not freshness["existing"]:
        print("freshness: no previous ledger to verify")
    elif freshness["ok"]:
        print(
            f"freshness: no drift ({len(freshness['added'])} new row(s), "
            f"{len(freshness['improved'])} improved)"
        )
    else:
        for problem in freshness["problems"]:
            print(f"DRIFT {problem}")
    print("ledger verified" if current["ok"] and freshness["ok"] else "ledger NOT verified")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / LEDGER_NAME
    path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    print(f"ledger: {path}")
    return 0 if current["ok"] and freshness["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
