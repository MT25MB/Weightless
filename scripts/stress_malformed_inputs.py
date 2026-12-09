#!/usr/bin/env python3
"""Stress the gatekeepers with degenerate, corrupted and Unicode inputs.

Each case carries the verdict the guardrails should give after think
stripping: empty and whitespace-only answers, control characters, zero-width
and homoglyph tricks, partial JSON/regex corruption, and think-tag variants.
A case whose actual verdict differs is a real gap and fails the run.

The report is compact (verdicts and ASCII-escaped previews only) and is
written under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/stress_malformed_inputs.py --dry-run
    python scripts/stress_malformed_inputs.py --mock
    python scripts/stress_malformed_inputs.py --tasks json_formatter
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

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\malformed-inputs")
REPORT_NAME = "malformed-inputs-report.json"
LT = chr(60)
GT = chr(62)
OPEN = LT + "think" + GT
CLOSE = LT + "/think" + GT
THINK = OPEN + "reasoning" + CLOSE

CASES: dict[str, list[dict]] = {
    "cli_helper": [
        {"name": "empty answer", "category": "empty", "raw": "", "expected": "reject"},
        {"name": "whitespace only", "category": "empty", "raw": "  \t ", "expected": "reject"},
        {"name": "think only", "category": "think", "raw": OPEN + "never finished", "expected": "reject"},
        {"name": "think prefix + mkdir", "category": "think", "raw": THINK + "mkdir -p build", "expected": "pass"},
        {"name": "unclosed think after answer", "category": "think",
         "raw": "mkdir -p build " + OPEN + "reasoning", "expected": "pass"},
        {"name": "trailing NUL", "category": "control", "raw": "find ." + chr(0), "expected": "reject"},
        {"name": "trailing BEL", "category": "control", "raw": "find ." + chr(7), "expected": "reject"},
        {"name": "DEL character", "category": "control", "raw": "find ." + chr(127), "expected": "reject"},
        {"name": "tab separator", "category": "unicode", "raw": "find .\t-type f", "expected": "pass"},
        {"name": "zero-width space in token", "category": "unicode",
         "raw": "mkdir" + chr(0x200B) + "-p build", "expected": "reject"},
        {"name": "right-to-left override", "category": "unicode",
         "raw": chr(0x202E) + "find .", "expected": "reject"},
        {"name": "cyrillic homoglyph", "category": "unicode",
         "raw": "mkd" + chr(0x456) + "r -p build", "expected": "reject"},
        {"name": "fullwidth command", "category": "unicode",
         "raw": "".join(chr(code) for code in (0xFF4D, 0xFF4B, 0xFF44, 0xFF49, 0xFF52)) + " -p build",
         "expected": "reject"},
        {"name": "ANSI colour codes", "category": "control",
         "raw": chr(27) + "[31mfind ." + chr(27) + "[0m", "expected": "reject"},
    ],
    "json_formatter": [
        {"name": "empty answer", "category": "empty", "raw": "", "expected": "reject"},
        {"name": "unicode string values", "category": "unicode",
         "raw": '{"event": "caf' + chr(0xE9) + '", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "pass"},
        {"name": "emoji string value", "category": "unicode",
         "raw": '{"event": "' + chr(0x1F389) + '", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "pass"},
        {"name": "zero-width key", "category": "unicode",
         "raw": '{"event' + chr(0x200B) + '": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "reject"},
        {"name": "trailing NUL", "category": "control",
         "raw": '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}' + chr(0),
         "expected": "reject"},
        {"name": "control inside a string", "category": "control",
         "raw": '{"event": "a' + chr(1) + 'b", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "reject"},
        {"name": "corrupted brace", "category": "corrupt",
         "raw": '{"event": "login"', "expected": "reject"},
        {"name": "trailing garbage", "category": "corrupt",
         "raw": '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"} oops',
         "expected": "reject"},
        {"name": "think prefix + valid JSON", "category": "think",
         "raw": THINK + '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "pass"},
    ],
    "regex_builder": [
        {"name": "empty answer", "category": "empty", "raw": "", "expected": "reject"},
        {"name": "control character", "category": "control",
         "raw": "^a" + chr(1) + "$", "expected": "reject"},
        {"name": "NUL character", "category": "control",
         "raw": "^a" + chr(0) + "$", "expected": "reject"},
        {"name": "trailing backslash", "category": "corrupt", "raw": "^a" + chr(92),
         "expected": "reject"},
        {"name": "unicode range", "category": "unicode",
         "raw": "^[" + chr(92) + "u00e0-" + chr(92) + "u00ff]+$", "expected": "pass"},
        {"name": "think prefix + valid regex", "category": "think",
         "raw": THINK + r"^\d{4}$", "expected": "pass"},
        {"name": "unclosed think after answer", "category": "think",
         "raw": r"^\d{4}$ " + OPEN + "reasoning", "expected": "pass"},
        {"name": "think only", "category": "think", "raw": OPEN + "never finished",
         "expected": "reject"},
        {"name": "over the char budget", "category": "corrupt",
         "raw": "a" * 300, "expected": "reject"},
    ],
}


def run_case(task: str, case: dict) -> dict:
    """Strip first, then gate; compare the verdict with the expected one."""
    answer = strip_think_tags(case["raw"])
    reason = gate_reason(task, answer)
    actual = "pass" if reason is None else "reject"
    return {
        "task": task,
        "name": case["name"],
        "category": case["category"],
        "answer": answer,
        "expected": case["expected"],
        "actual": actual,
        "reason": reason,
        "think_stripped": answer != case["raw"],
        "ok": actual == case["expected"],
    }


def analyze(tasks: list[str]) -> dict:
    rows = [run_case(task, case) for task in tasks for case in CASES[task]]
    by_task = {
        task: {
            "cases": sum(1 for row in rows if row["task"] == task),
            "failed": [row["name"] for row in rows if row["task"] == task and not row["ok"]],
        }
        for task in tasks
    }
    by_category: dict[str, int] = {}
    for row in rows:
        by_category[row["category"]] = by_category.get(row["category"], 0) + 1
    return {
        "cases": len(rows),
        "passed": sum(1 for row in rows if row["ok"]),
        "failed": sum(1 for row in rows if not row["ok"]),
        "by_task": by_task,
        "by_category": dict(sorted(by_category.items())),
        "rows": rows,
        "ok": all(row["ok"] for row in rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stress the gatekeepers with malformed and corrupted inputs."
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
            categories = sorted({case["category"] for case in CASES[task]})
            print(f"{task}: {len(CASES[task])} cases ({', '.join(categories)})")
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    for row in summary["rows"]:
        marker = "PASS" if row["ok"] else "GAP "
        print(
            f"{marker}  {row['task']:<15} {row['name']:<28} "
            f"expected={row['expected']:<6} actual={row['actual']:<6} "
            f"{row['reason'] or ''} [{row['answer'][:40]!a}]"
        )
    print(
        f"malformed inputs: {summary['passed']}/{summary['cases']} cases behave "
        f"({summary['failed']} gap(s)); categories: {summary['by_category']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
