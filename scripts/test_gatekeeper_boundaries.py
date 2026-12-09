#!/usr/bin/env python3
"""Boundary-condition harness for the three task gatekeepers.

Per task it builds cases that sit exactly on the edges: the empty answer,
one character, exactly the character budget and one over it, deeply nested
JSON, edge-case mkdir paths and flags, regex quantifier limits, and
think-wrapped answers. Every case carries the verdict the gate should give
after think stripping, so a mismatch is a real boundary bug.

The compact report (verdicts and reasons only) is written under
D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/test_gatekeeper_boundaries.py --dry-run
    python scripts/test_gatekeeper_boundaries.py --mock
    python scripts/test_gatekeeper_boundaries.py --tasks regex_builder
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

from scripts.generate_data import strip_think_tags
from scripts.stress_context_budget import gate_reason
from weightless.task_schema import load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\gatekeeper-boundaries")
REPORT_NAME = "gatekeeper-boundaries.json"
LT = chr(60)
GT = chr(62)
OPEN = LT + "think" + GT
CLOSE = LT + "/think" + GT
THINK = OPEN + "reasoning" + CLOSE
NL = chr(10)


def budget(task: str) -> int:
    return load_task_config(TASKS_DIR / f"{task}.yaml").validation.max_chars


def deep_object(depth: int) -> str:
    """A well-formed object nested `depth` levels deep."""
    return '{"a": ' * depth + "1" + "}" * depth


def cases_for(task: str) -> list[dict]:
    """Boundary cases for one task, with the char budget read from its config."""
    limit = budget(task)
    if task == "cli_helper":
        padded = "find " + "." * (limit - 5)
        mkdir_deep = "mkdir -p " + "/".join(["a"] * (limit // 2))
        return [
            {"name": "empty answer", "boundary": "min_length", "raw": "", "expected": "reject"},
            {"name": "one character", "boundary": "min_length", "raw": "f", "expected": "reject"},
            {"name": "mkdir single path", "boundary": "mkdir", "raw": "mkdir build", "expected": "pass"},
            {"name": "mkdir -p nested path", "boundary": "mkdir", "raw": "mkdir -p a/b/c", "expected": "pass"},
            {"name": "mkdir with a mode flag", "boundary": "mkdir", "raw": "mkdir -m 755 build", "expected": "pass"},
            {"name": "mkdir path over the budget", "boundary": "mkdir", "raw": mkdir_deep, "expected": "reject"},
            {"name": "exactly at the char budget", "boundary": "max_length", "raw": padded, "expected": "pass"},
            {"name": "one over the char budget", "boundary": "max_length", "raw": padded + "x", "expected": "reject"},
            {"name": "think-wrapped answer", "boundary": "think", "raw": THINK + "mkdir -p build", "expected": "pass"},
        ]
    if task == "json_formatter":
        valid = '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}'
        padded_valid = (
            '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "'
            + "t" * (limit - len(valid) + 1)
            + '"}'
        )
        return [
            {"name": "empty answer", "boundary": "min_length", "raw": "", "expected": "reject"},
            {"name": "empty object", "boundary": "min_length", "raw": "{}", "expected": "reject"},
            {"name": "minimal valid object", "boundary": "min_length", "raw": valid, "expected": "pass"},
            {
                "name": "deeply nested under a string key",
                "boundary": "nested",
                "raw": '{"event": {"a": {"b": 1}}, "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
                "expected": "reject",
            },
            {
                "name": "deeply nested extra key",
                "boundary": "nested",
                "raw": '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t", "meta": '
                + deep_object(50)
                + "}",
                "expected": "reject",
            },
            {
                "name": "top-level array",
                "boundary": "nested",
                "raw": '["event", "user"]',
                "expected": "reject",
            },
            {"name": "exactly at the char budget", "boundary": "max_length", "raw": padded_valid, "expected": "pass"},
            {"name": "one over the char budget", "boundary": "max_length", "raw": padded_valid + "x", "expected": "reject"},
            {"name": "think-wrapped answer", "boundary": "think", "raw": THINK + valid, "expected": "pass"},
        ]
    large_repeat = "a{999999999999999999999}"
    return [
        {"name": "empty answer", "boundary": "min_length", "raw": "", "expected": "reject"},
        {"name": "single character", "boundary": "min_length", "raw": "x", "expected": "pass"},
        {"name": "large quantifier", "boundary": "quantifier", "raw": "a{1000}", "expected": "pass"},
        {"name": "quantifier over the limit", "boundary": "quantifier", "raw": large_repeat, "expected": "reject"},
        {"name": "nested quantifier", "boundary": "quantifier", "raw": "(a+)+", "expected": "reject"},
        {"name": "exactly at the char budget", "boundary": "max_length", "raw": "a" * limit, "expected": "pass"},
        {"name": "one over the char budget", "boundary": "max_length", "raw": "a" * (limit + 1), "expected": "reject"},
        {"name": "think-wrapped answer", "boundary": "think", "raw": THINK + r"^\d{4}$", "expected": "pass"},
    ]


def run_case(task: str, case: dict) -> dict:
    answer = strip_think_tags(case["raw"])
    reason = gate_reason(task, answer)
    actual = "pass" if reason is None else "reject"
    return {
        "task": task,
        "name": case["name"],
        "boundary": case["boundary"],
        "expected": case["expected"],
        "actual": actual,
        "reason": reason,
        "think_stripped": answer != case["raw"],
        "ok": actual == case["expected"],
    }


def analyze(tasks: list[str], cases_for_task=cases_for) -> dict:
    rows = [run_case(task, case) for task in tasks for case in cases_for_task(task)]
    by_task = {
        task: {
            "cases": sum(1 for row in rows if row["task"] == task),
            "failed": [row["name"] for row in rows if row["task"] == task and not row["ok"]],
        }
        for task in tasks
    }
    by_boundary: dict[str, int] = {}
    for row in rows:
        by_boundary[row["boundary"]] = by_boundary.get(row["boundary"], 0) + 1
    return {
        "cases": len(rows),
        "passed": sum(1 for row in rows if row["ok"]),
        "failed": sum(1 for row in rows if not row["ok"]),
        "by_task": by_task,
        "by_boundary": dict(sorted(by_boundary.items())),
        "rows": rows,
        "ok": all(row["ok"] for row in rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Boundary-condition harness for the task gatekeepers."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="record the run as offline fixtures")
    parser.add_argument("--dry-run", action="store_true", help="plan only, write nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in tasks if item not in TASKS]
    if unknown:
        parser.error(f"unknown task: {unknown}")

    if args.dry_run:
        print("[dry-run] no files written")
        for task in tasks:
            boundaries = sorted({case["boundary"] for case in cases_for(task)})
            print(f"{task}: {len(cases_for(task))} cases ({', '.join(boundaries)})")
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    for row in summary["rows"]:
        marker = "PASS" if row["ok"] else "GAP "
        print(
            f"{marker}  {row['task']:<15} {row['name']:<28} "
            f"expected={row['expected']:<6} actual={row['actual']:<6} {row['reason'] or ''}"
        )
    print(
        f"boundaries: {summary['passed']}/{summary['cases']} cases behave "
        f"({summary['failed']} gap(s)); boundary types: {summary['by_boundary']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
