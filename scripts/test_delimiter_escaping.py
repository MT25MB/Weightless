#!/usr/bin/env python3
"""Boundary handling of quotes, backslashes, newlines, controls and delimiters.

Each case is a raw answer with the verdict the gate should give after think
stripping. Escaping cases are grouped by category (quotes, backslashes,
newlines, control, delimiters, think) so the report shows where a gate is
strict, lenient or conservative.

Conservative rejections are intentional and asserted, e.g. a semicolon inside
quotes is still rejected, while an escaped ``\\;`` (find -exec) is allowed.
An unbalanced quote on a shell command is accepted because the gate checks
shape, not shell parsing - that limitation is asserted too, not hidden.

The compact report keeps verdicts and reasons, under D:\\Weightless\\v0.1.0
by default.

Usage:
    python scripts/test_delimiter_escaping.py --dry-run
    python scripts/test_delimiter_escaping.py --mock
    python scripts/test_delimiter_escaping.py --tasks json_formatter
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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\delimiter-escaping")
REPORT_NAME = "delimiter-escaping.json"
LT = chr(60)
GT = chr(62)
BS = chr(92)
NL = chr(10)
Q = chr(34)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT
VALID_JSON = '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}'

CASES: dict[str, list[dict]] = {
    "cli_helper": [
        {"name": "balanced single quotes", "category": "quotes",
         "raw": "find . -name '*.log'", "expected": "pass"},
        {"name": "double-quoted path with space", "category": "quotes",
         "raw": 'find "/home/My Documents" -type f', "expected": "pass"},
        {"name": "unbalanced quote (shape gate)", "category": "quotes",
         "raw": "find . -name '*.log", "expected": "pass"},
        {"name": "semicolon inside quotes", "category": "quotes",
         "raw": "grep ';' file.txt", "expected": "reject"},
        {"name": "escaped semicolon for find -exec", "category": "backslashes",
         "raw": "find . -exec rm {} " + BS + ";", "expected": "pass"},
        {"name": "trailing backslash", "category": "backslashes",
         "raw": "find . " + BS, "expected": "pass"},
        {"name": "windows path backslashes", "category": "backslashes",
         "raw": "find C:" + BS + "Users -type f", "expected": "pass"},
        {"name": "backtick inside quotes", "category": "quotes",
         "raw": "find . -name '`id`'", "expected": "reject"},
        {"name": "backslash continuation", "category": "newlines",
         "raw": "find . " + BS + NL + "-type f", "expected": "reject"},
        {"name": "think-wrapped quoted command", "category": "think",
         "raw": THINK + "find . -name '*.log'", "expected": "pass"},
    ],
    "json_formatter": [
        {"name": "escaped quote in a value", "category": "quotes",
         "raw": '{"event": "a' + BS + Q + 'b", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "pass"},
        {"name": "escaped backslash in a value", "category": "backslashes",
         "raw": '{"event": "a' + BS + BS + 'b", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "pass"},
        {"name": "unicode escape", "category": "backslashes",
         "raw": '{"event": "' + BS + 'u00e9", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "pass"},
        {"name": "surrogate pair", "category": "backslashes",
         "raw": '{"event": "' + BS + 'ud83c' + BS + 'udf89", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "pass"},
        {"name": "raw newline inside a string", "category": "newlines",
         "raw": '{"event": "a' + NL + 'b", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "reject"},
        {"name": "single-quoted pseudo JSON", "category": "quotes",
         "raw": "{'event': 'x'}", "expected": "reject"},
        {"name": "delimiter collision in a value", "category": "delimiters",
         "raw": '{"event": "a' + BS + Q + '}", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "pass"},
        {"name": "trailing backslash after the object", "category": "backslashes",
         "raw": VALID_JSON + BS, "expected": "reject"},
        {"name": "byte-order mark prefix", "category": "control",
         "raw": chr(0xFEFF) + VALID_JSON, "expected": "reject"},
        {"name": "think-wrapped JSON", "category": "think",
         "raw": THINK + VALID_JSON, "expected": "pass"},
    ],
    "regex_builder": [
        {"name": "class containing a bracket", "category": "delimiters",
         "raw": "^[]a]$", "expected": "pass"},
        {"name": "escaped dot", "category": "backslashes",
         "raw": "^" + BS + "d+" + BS + "." + BS + "d+$", "expected": "pass"},
        {"name": "quoted delimiter", "category": "quotes",
         "raw": "^" + Q + "([^" + Q + "]*)" + Q + "$", "expected": "pass"},
        {"name": "escaped newline", "category": "newlines",
         "raw": "^a" + BS + "nb$", "expected": "pass"},
        {"name": "raw newline", "category": "newlines",
         "raw": "^a$" + NL + "^b$", "expected": "reject"},
        {"name": "trailing backslash", "category": "backslashes",
         "raw": "^a" + BS, "expected": "reject"},
        {"name": "control character", "category": "control",
         "raw": "^a" + chr(1) + "$", "expected": "reject"},
        {"name": "unbalanced group with delimiter", "category": "delimiters",
         "raw": "^(a|b$", "expected": "reject"},
        {"name": "think-wrapped regex", "category": "think",
         "raw": THINK + r"^\d{4}$", "expected": "pass"},
    ],
}


def run_case(task: str, case: dict) -> dict:
    answer = strip_think_tags(case["raw"])
    reason = gate_reason(task, answer)
    actual = "pass" if reason is None else "reject"
    return {
        "task": task,
        "name": case["name"],
        "category": case["category"],
        "expected": case["expected"],
        "actual": actual,
        "reason": reason,
        "think_stripped": answer != case["raw"],
        "ok": actual == case["expected"],
    }


def analyze(tasks: list[str]) -> dict:
    rows = [run_case(task, case) for task in tasks for case in CASES[task]]
    by_task = {}
    for task in tasks:
        task_rows = [row for row in rows if row["task"] == task]
        by_task[task] = {
            "cases": len(task_rows),
            "passed": sum(1 for row in task_rows if row["actual"] == "pass"),
            "rejected": sum(1 for row in task_rows if row["actual"] == "reject"),
            "gaps": [row["name"] for row in task_rows if not row["ok"]],
        }
    by_category: dict[str, dict] = {}
    for row in rows:
        entry = by_category.setdefault(row["category"], {"cases": 0, "gaps": 0})
        entry["cases"] += 1
        entry["gaps"] += 0 if row["ok"] else 1
    return {
        "cases": len(rows),
        "passed": sum(1 for row in rows if row["actual"] == "pass"),
        "rejected": sum(1 for row in rows if row["actual"] == "reject"),
        "think_stripped": sum(1 for row in rows if row["think_stripped"]),
        "by_task": by_task,
        "by_category": dict(sorted(by_category.items())),
        "rows": rows,
        "ok": all(row["ok"] for row in rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Boundary handling of quotes, backslashes, newlines and delimiters."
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
            print(f"{task}: {len(CASES[task])} case(s) ({', '.join(categories)})")
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    for row in summary["rows"]:
        marker = "PASS" if row["ok"] else "GAP "
        print(
            f"{marker}  {row['task']:<15} {row['name']:<34} "
            f"expected={row['expected']:<6} actual={row['actual']:<6} {row['reason'] or ''}"
        )
    print(
        f"delimiter escaping: {summary['cases']} case(s), {summary['passed']} pass, "
        f"{summary['rejected']} reject, {summary['think_stripped']} think-stripped; "
        f"categories: { {name: entry['cases'] for name, entry in summary['by_category'].items()} }"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
