#!/usr/bin/env python3
"""Unified pre-push parity and honesty gate.

Runs four sections and exits non-zero unless all of them pass:

* artifacts  - each requested Q8_0/Q4_K_M GGUF for the tasks resolves under
               the model dir, is non-empty and gets a SHA-256; missing ones
               are labelled ``unmeasured`` (use --mock offline).
* parity     - per task, every requested quant must be present, so a task is
               never half-verified; incomplete rows say which quant is
               unmeasured instead of guessing a number.
* gates      - the deterministic gatekeeper self-check after think stripping
               (mkdir allow-list, safe CLI, strict JSON, valid regex).
* benchmarks - benchmark reports and the site payload keep explicit
               mock/measured labels, and unmeasured baseline/candidate/
               hardware-tier rows never carry fabricated numbers.

Usage:
    python scripts/run_parity_gate.py --dry-run
    python scripts/run_parity_gate.py --mock
    python scripts/run_parity_gate.py --quants Q4_K_M --tasks cli_helper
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

from scripts.verify_release_parity import (
    DEFAULT_BENCHMARKS_DIR,
    DEFAULT_MODEL_DIR,
    DEFAULT_SITE_DATA,
    TASKS,
    check_artifacts,
    check_benchmarks,
    check_gates,
)
from weightless.router import QUANTS

PRESENT_STATUSES = {"verified", "mock"}


def parity_rows(artifacts: dict, quants: list[str], tasks: list[str]) -> list[dict]:
    """Per task: is every requested quant present? Never invent one."""
    rows = []
    for task in tasks:
        statuses = {
            quant: (artifacts.get(f"{task}:{quant}") or {"status": "missing"})["status"]
            for quant in quants
        }
        present = [quant for quant, status in statuses.items() if status in PRESENT_STATUSES]
        missing = [quant for quant in quants if quant not in present]
        rows.append(
            {
                "task": task,
                "quants": statuses,
                "present": len(present),
                "required": len(quants),
                "complete": not missing,
                "label": (
                    None
                    if not missing
                    else f"unmeasured: {task} lacks {','.join(missing)} artifact(s)"
                ),
            }
        )
    return rows


def run_gate(args: argparse.Namespace) -> dict:
    artifacts = check_artifacts(args.model_dir, args.quants, args.tasks, mock=args.mock)
    parity = parity_rows(artifacts["artifacts"], args.quants, args.tasks)
    checks = {
        "artifacts": artifacts,
        "parity": {"ok": all(row["complete"] for row in parity), "rows": parity},
        "gates": check_gates(args.tasks),
        "benchmarks": check_benchmarks(args.benchmarks_dir, args.site_data, mock=args.mock),
    }
    return {"checks": checks, "ok": all(entry["ok"] for entry in checks.values())}


def describe_plan(args: argparse.Namespace) -> list[str]:
    return [
        f"artifacts: {','.join(args.quants)} for {','.join(args.tasks)} "
        f"under {args.model_dir}" + (" [mock]" if args.mock else ""),
        f"parity: every task needs all of {','.join(args.quants)}",
        f"gates: deterministic gate self-check for {','.join(args.tasks)}",
        f"benchmarks: label and placeholder honesty in {args.benchmarks_dir} "
        f"and {args.site_data}" + (" [mock]" if args.mock else ""),
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified pre-push parity and honesty gate."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--out-json", type=Path, help="optional JSON report path")
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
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
    args.quants = quants
    args.tasks = tasks

    if args.dry_run:
        print("[dry-run] no checks run, no files written")
        for line in describe_plan(args):
            print(line)
        return 0

    summary = run_gate(args)
    for name, entry in summary["checks"].items():
        marker = "PASS" if entry["ok"] else "FAIL"
        if name == "artifacts":
            verified = sum(
                1 for item in entry["artifacts"].values() if item["status"] == "verified"
            )
            detail = (
                f"{verified}/{len(entry['artifacts'])} verified"
                + (" [mock]" if entry["mock"] else "")
                + (f"; problems: {entry['problems']}" if entry["problems"] else "")
            )
        elif name == "parity":
            complete = sum(1 for row in entry["rows"] if row["complete"])
            labels = [row["label"] for row in entry["rows"] if row["label"]]
            detail = f"{complete}/{len(entry['rows'])} tasks complete" + (
                f"; {labels}" if labels else ""
            )
        elif name == "gates":
            passed = sum(1 for row in entry["results"] if row["ok"])
            detail = f"{passed}/{entry['cases']} cases behave"
        else:
            detail = (
                f"{entry['reports']} report(s), {len(entry['warnings'])} warning(s)"
                + (f"; problems: {entry['problems']}" if entry["problems"] else "")
            )
        print(f"{marker}  {name:<12} {detail}")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"report: {args.out_json}")
    print("parity verified" if summary["ok"] else "parity gate FAILED")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
