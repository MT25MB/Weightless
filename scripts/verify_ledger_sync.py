#!/usr/bin/env python3
"""Verify that the ledger syncs faithfully and deterministically.

Builds the ledger (artifacts, gates, benchmarks, unmeasured labels) twice and
checks the properties a synced ledger must have:

* deterministic  - two builds from the same sources are identical,
* json_serializable - no Path or set leaks into the payload,
* round_trip     - serialize then parse equals the original,
* labels         - every non-measured row has an ``unmeasured`` label and no
                   numbers, and every measured benchmark has its figures,
* section_consistency - the recorded ``ok`` equals what the sections say,
* file_round_trip - (when written) the file on disk parses back identically.

The snapshot is written under D:\\Weightless\\v0.1.0 by default; --dry-run
verifies in memory only.

Usage:
    python scripts/verify_ledger_sync.py --dry-run
    python scripts/verify_ledger_sync.py --mock
    python scripts/verify_ledger_sync.py --quants Q4_K_M
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\ledger-sync-verify")
REPORT_NAME = "ledger-sync-verify.json"


def build_snapshot(
    model_dir: Path, benchmarks_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    gates = guardrail_rows(tasks)
    benchmarks = collect_benchmarks(benchmarks_dir, quants, mock=mock)
    unmeasured = [
        {"row": key, "label": entry["label"]}
        for key, entry in artifacts["artifacts"].items()
        if entry.get("label")
    ]
    unmeasured.extend(
        {"row": "benchmarks", "label": f"unmeasured: mock-only report {name}"}
        for name in benchmarks["mock_reports"]
    )
    ok = (
        artifacts["ok"]
        and all(entry["ok"] for entry in gates.values())
        and not benchmarks["placeholder_problems"]
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/verify_ledger_sync.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "benchmarks": benchmarks,
        "unmeasured": unmeasured,
        "ok": ok,
    }


def label_problems(snapshot: dict) -> list[str]:
    """Unmeasured rows must be labelled and empty; measured ones must have data."""
    problems = []
    for key, entry in (snapshot.get("artifacts") or {}).items():
        status = entry.get("status")
        if status == "verified":
            if not entry.get("bytes") or len(str(entry.get("sha256") or "")) != 64:
                problems.append(f"{key}: verified without bytes or SHA-256")
            continue
        if not str(entry.get("label", "")).startswith("unmeasured:"):
            problems.append(f"{key}: {status} row without an unmeasured label")
        if entry.get("bytes") is not None or entry.get("sha256"):
            problems.append(f"{key}: unmeasured row carries numbers")
    for item in snapshot.get("unmeasured") or []:
        if not str(item.get("label", "")).startswith("unmeasured:"):
            problems.append(f"unmeasured entry {item.get('row')}: bad label")
    for entry in (snapshot.get("benchmarks") or {}).get("measured", []):
        if entry.get("p95_latency_ms") is None or entry.get("tokens_per_second") is None:
            problems.append(f"benchmark {entry.get('report')}: measured without figures")
    return problems


def section_problems(snapshot: dict) -> list[str]:
    """The recorded ok flag must equal what the sections say."""
    artifacts = snapshot.get("artifacts") or {}
    gates = snapshot.get("gates") or {}
    benchmarks = snapshot.get("benchmarks") or {}
    expected = (
        all(entry.get("status") in {"verified", "mock"} for entry in artifacts.values())
        and all(entry.get("ok") for entry in gates.values())
        and not benchmarks.get("placeholder_problems")
    )
    if snapshot.get("ok") != expected:
        return [f"ok: recorded {snapshot.get('ok')}, sections say {expected}"]
    return []


def check(name: str, ok: bool, detail: str | None = None) -> dict:
    return {"check": name, "ok": ok, "detail": detail}


def verify_sync(build: Callable[[], dict]) -> dict:
    """Run the sync checks against a ledger builder."""
    first = build()
    second = build()
    checks = [check("deterministic", first == second, None if first == second else "two builds differ")]
    serialized: str | None = None
    try:
        serialized = json.dumps(first)
    except TypeError as exc:
        checks.append(check("json_serializable", False, str(exc)))
    else:
        checks.append(check("json_serializable", True))
    if serialized is not None:
        checks.append(check("round_trip", json.loads(serialized) == first))
    labels = label_problems(first)
    checks.append(check("labels", not labels, "; ".join(labels) or None))
    sections = section_problems(first)
    checks.append(check("section_consistency", not sections, "; ".join(sections) or None))
    return {
        "checks": checks,
        "snapshot": first,
        "ok": all(entry["ok"] for entry in checks),
    }


def file_round_trip(path: Path, snapshot: dict) -> dict:
    try:
        restored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return check("file_round_trip", False, str(exc))
    return check("file_round_trip", restored == snapshot)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify that the ledger syncs faithfully and deterministically."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="verify without writing")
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

    def build() -> dict:
        return build_snapshot(
            args.model_dir, args.benchmarks_dir, quants, tasks, mock=args.mock
        )

    result = verify_sync(build)
    checks = list(result["checks"])
    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / REPORT_NAME
        path.write_text(json.dumps(result["snapshot"], indent=2) + "\n", encoding="utf-8")
        checks.append(file_round_trip(path, result["snapshot"]))
        print(f"snapshot: {path}")
    for entry in checks:
        marker = "PASS" if entry["ok"] else "FAIL"
        detail = f" ({entry['detail']})" if entry["detail"] else ""
        print(f"{marker}  {entry['check']}{detail}")
    problems = len(label_problems(result["snapshot"]))
    summary = result["snapshot"]
    print(
        f"ledger sync: {sum(1 for entry in summary['artifacts'].values() if entry['status'] == 'verified')}"
        f"/{len(summary['artifacts'])} artifacts verified, "
        f"{len(summary['unmeasured'])} unmeasured label(s), {problems} label problem(s)"
    )
    ok = all(entry["ok"] for entry in checks) and not problems
    print("ledger sync verified" if ok else "ledger sync FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
