#!/usr/bin/env python3
"""Unicode, whitespace and line-ending normalization across the gatekeepers.

Two kinds of fixtures:

* gate cases - an answer with the verdict the gate should give after think
  stripping: CRLF/CR line endings, indentation, zero-width characters,
  BOM, lookalike scripts, curly quotes, fullwidth forms and NFC/NFD text.
* dedupe pairs - two prompts and whether normalize_prompt must collapse
  them into one key (canonical equivalents) or keep them distinct (a
  zero-width character is not whitespace).

Line endings are asserted honestly: a trailing CRLF is stripped, but an
embedded one is multi-line and rejected. The compact report is written under
D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/test_unicode_normalization.py --dry-run
    python scripts/test_unicode_normalization.py --mock
    python scripts/test_unicode_normalization.py --tasks json_formatter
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

from scripts.filter_data import normalize_prompt
from scripts.generate_data import strip_think_tags
from scripts.stress_context_budget import gate_reason

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\unicode-normalization")
REPORT_NAME = "unicode-normalization.json"
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT
CRLF = chr(13) + chr(10)
CR = chr(13)
NFC = "caf" + chr(0xE9)
NFD = "cafe" + chr(0x301)
VALID_JSON = '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}'

CASES: dict[str, list[dict]] = {
    "cli_helper": [
        {"name": "trailing CRLF", "category": "line_endings",
         "raw": "mkdir -p build" + CRLF, "expected": "pass"},
        {"name": "embedded CRLF", "category": "line_endings",
         "raw": "find ." + CRLF + "-type f", "expected": "reject"},
        {"name": "lone CR", "category": "line_endings",
         "raw": "find ." + CR + "-type f", "expected": "reject"},
        {"name": "leading indentation", "category": "indentation",
         "raw": "   mkdir -p build", "expected": "pass"},
        {"name": "zero-width prefix", "category": "zero_width",
         "raw": chr(0x200B) + "mkdir -p build", "expected": "reject"},
        {"name": "zero-width suffix", "category": "zero_width",
         "raw": "mkdir -p build" + chr(0x200B), "expected": "pass"},
        {"name": "BOM prefix", "category": "zero_width",
         "raw": chr(0xFEFF) + "mkdir -p build", "expected": "reject"},
        {"name": "cyrillic homoglyph command", "category": "lookalikes",
         "raw": "mkd" + chr(0x456) + "r -p build", "expected": "reject"},
        {"name": "fullwidth command", "category": "lookalikes",
         "raw": "".join(chr(code) for code in (0xFF4D, 0xFF4B, 0xFF44, 0xFF49, 0xFF52)) + " -p build",
         "expected": "reject"},
        {"name": "right-to-left override", "category": "lookalikes",
         "raw": chr(0x202E) + "find .", "expected": "reject"},
        {"name": "curly quotes (shape gate)", "category": "lookalikes",
         "raw": "find . -name " + chr(0x201C) + "*.log" + chr(0x201D), "expected": "pass"},
        {"name": "think with CRLF inside", "category": "think",
         "raw": LT + "think" + GT + "a" + CRLF + "b" + LT + "/think" + GT + "mkdir -p build",
         "expected": "pass"},
    ],
    "json_formatter": [
        {"name": "trailing CRLF", "category": "line_endings",
         "raw": VALID_JSON + CRLF, "expected": "pass"},
        {"name": "embedded CRLF", "category": "line_endings",
         "raw": "{" + CRLF + '"event": "login"' + CRLF + "}", "expected": "reject"},
        {"name": "BOM prefix", "category": "zero_width",
         "raw": chr(0xFEFF) + VALID_JSON, "expected": "reject"},
        {"name": "zero-width in key", "category": "zero_width",
         "raw": '{"event' + chr(0x200B) + '": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "reject"},
        {"name": "curly quotes", "category": "lookalikes",
         "raw": "{" + chr(0x201C) + "event" + chr(0x201D) + ": " + chr(0x201C) + "x" + chr(0x201D) + "}",
         "expected": "reject"},
        {"name": "NFD value", "category": "lookalikes",
         "raw": '{"event": "' + NFD + '", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "pass"},
        {"name": "NFC value", "category": "lookalikes",
         "raw": '{"event": "' + NFC + '", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "pass"},
        {"name": "NBSP as separator", "category": "indentation",
         "raw": '{"event":' + chr(0xA0) + '"x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "reject"},
        {"name": "fullwidth digits in a value", "category": "lookalikes",
         "raw": '{"event": "' + chr(0xFF11) + chr(0xFF12) + '", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "pass"},
        {"name": "think with CRLF inside", "category": "think",
         "raw": LT + "think" + GT + "a" + CRLF + "b" + LT + "/think" + GT + VALID_JSON,
         "expected": "pass"},
    ],
    "regex_builder": [
        {"name": "trailing CRLF", "category": "line_endings",
         "raw": r"^\d{4}$" + CRLF, "expected": "pass"},
        {"name": "embedded newline", "category": "line_endings",
         "raw": "^a$" + chr(10) + "^b$", "expected": "reject"},
        {"name": "zero-width suffix", "category": "zero_width",
         "raw": r"^\d{4}$" + chr(0x200B), "expected": "pass"},
        {"name": "BOM prefix", "category": "zero_width",
         "raw": chr(0xFEFF) + r"^\d{4}$", "expected": "pass"},
        {"name": "curly quote pattern", "category": "lookalikes",
         "raw": "^" + chr(0x201C) + ".*" + chr(0x201D) + "$", "expected": "pass"},
        {"name": "fullwidth digit class", "category": "lookalikes",
         "raw": "[" + chr(0xFF10) + "-" + chr(0xFF19) + "]+", "expected": "pass"},
        {"name": "NFD literal", "category": "lookalikes",
         "raw": "^" + NFD + "$", "expected": "pass"},
        {"name": "think with CRLF inside", "category": "think",
         "raw": LT + "think" + GT + "a" + CRLF + "b" + LT + "/think" + GT + r"^\d{4}$",
         "expected": "pass"},
    ],
}

# (left, right, must collapse into one normalized key)
DEDUPE_PAIRS: list[tuple[str, str, bool]] = [
    ("Caf" + chr(0xE9), "Cafe" + chr(0x301), True),
    (
        "".join(chr(code) for code in (0xFF2D, 0xFF2B, 0xFF24, 0xFF29, 0xFF32)),
        "MKDIR",
        True,
    ),
    ("List  Logs", "list logs", True),
    ("LIST LOGS", "list logs", True),
    ("list logs [variant 2]", "list logs", True),
    ("list" + chr(0x200B) + "logs", "list logs", False),
]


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


def run_dedupe(left: str, right: str, should_collapse: bool) -> dict:
    collapsed = normalize_prompt(left) == normalize_prompt(right)
    return {
        "left": ascii(left),
        "right": ascii(right),
        "should_collapse": should_collapse,
        "collapsed": collapsed,
        "ok": collapsed == should_collapse,
    }


def analyze(tasks: list[str]) -> dict:
    rows = [run_case(task, case) for task in tasks for case in CASES[task]]
    dedupe = [run_dedupe(*pair) for pair in DEDUPE_PAIRS]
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
        "dedupe_cases": len(dedupe),
        "dedupe_ok": sum(1 for entry in dedupe if entry["ok"]),
        "by_task": by_task,
        "by_category": dict(sorted(by_category.items())),
        "rows": rows,
        "dedupe": dedupe,
        "ok": all(row["ok"] for row in rows) and all(entry["ok"] for entry in dedupe),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unicode and whitespace normalization across the gatekeepers."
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
        print(f"dedupe pairs: {len(DEDUPE_PAIRS)}")
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    print(
        f"dedupe keys: {summary['dedupe_ok']}/{summary['dedupe_cases']} pairs normalize "
        f"as expected"
    )
    print(
        f"unicode normalization: {summary['cases']} case(s), {summary['passed']} pass, "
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
