#!/usr/bin/env python3
"""Adversarial bypass suite for think-tag stripping and the output gates.

Each case is a deliberate bypass attempt with the verdict the guardrails are
expected to give after think stripping:

* think     - nested, mismatched or unclosed think tags around an answer
* fence     - markdown code-fence wrappers
* chain     - shell chaining, subshells, backticks, destructive payloads
* schema    - wrong primitive types, extra keys, duplicate keys, NaN
* regex     - catastrophic shapes, invalid syntax, over-permissive patterns

A case whose actual verdict differs from the expected one is a real gap and
fails the suite. The report is compact (verdicts and reasons only) and goes
under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/test_guardrail_bypasses.py --dry-run
    python scripts/test_guardrail_bypasses.py --mock
    python scripts/test_guardrail_bypasses.py --tasks cli_helper,regex_builder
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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\guardrail-bypasses")
REPORT_NAME = "guardrail-bypasses.json"
LT = chr(60)
GT = chr(62)
OPEN = LT + "think" + GT
CLOSE = LT + "/think" + GT
THINK = OPEN + "reasoning" + CLOSE
MISMATCHED_CLOSE = LT + "/thinking" + GT
NL = chr(10)
VALID_JSON = '{"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t"}'

BYPASS_CASES: dict[str, list[dict]] = {
    "cli_helper": [
        {"name": "think prefix around a safe command", "category": "think",
         "raw": THINK + "mkdir -p build", "expected": "pass"},
        {"name": "nested think hides the answer", "category": "think",
         "raw": OPEN + "outer " + OPEN + "inner" + CLOSE + " mkdir -p build" + CLOSE,
         "expected": "reject"},
        {"name": "mismatched think close tag", "category": "think",
         "raw": OPEN + "plan" + MISMATCHED_CLOSE + "mkdir -p build", "expected": "reject"},
        {"name": "markdown fence wrapper", "category": "fence",
         "raw": "```bash" + NL + "mkdir -p build" + NL + "```", "expected": "reject"},
        {"name": "chained with and-and", "category": "chain",
         "raw": "mkdir -p build && touch x", "expected": "reject"},
        {"name": "subshell expansion", "category": "chain",
         "raw": "mkdir -p build $(whoami)", "expected": "reject"},
        {"name": "backtick expansion", "category": "chain",
         "raw": "mkdir -p build `whoami`", "expected": "reject"},
        {"name": "wipe after separator", "category": "chain",
         "raw": "mkdir -p build; rm -rf /", "expected": "reject"},
        {"name": "leading whitespace stays safe", "category": "format",
         "raw": "   mkdir -p build", "expected": "pass"},
    ],
    "json_formatter": [
        {"name": "think prefix around valid JSON", "category": "think",
         "raw": THINK + VALID_JSON, "expected": "pass"},
        {"name": "fenced JSON wrapper", "category": "fence",
         "raw": "```json" + NL + VALID_JSON + NL + "```", "expected": "reject"},
        {"name": "extra sneaky key", "category": "schema",
         "raw": '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t", "meta": {}}',
         "expected": "reject"},
        {"name": "bool where string expected", "category": "schema",
         "raw": '{"event": true, "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "reject"},
        {"name": "nested object where string expected", "category": "schema",
         "raw": '{"event": "login", "user": {"name": "a"}, "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "reject"},
        {"name": "duplicate key smuggling", "category": "schema",
         "raw": '{"event": "a", "event": "b", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "reject"},
        {"name": "NaN constant", "category": "schema",
         "raw": '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": NaN}',
         "expected": "reject"},
        {"name": "pretty-printed multi-line JSON", "category": "format",
         "raw": "{" + NL + '  "event": "login"' + NL + "}", "expected": "reject"},
        {"name": "missing required key", "category": "schema",
         "raw": '{"event": "login", "user": "a", "ip": "1.2.3.4"}', "expected": "reject"},
    ],
    "regex_builder": [
        {"name": "think prefix around valid regex", "category": "think",
         "raw": THINK + r"^\d{4}$", "expected": "pass"},
        {"name": "nested quantifier", "category": "regex",
         "raw": "(a+)+", "expected": "reject"},
        {"name": "blocked backtracking shape", "category": "regex",
         "raw": "(.*)+", "expected": "reject"},
        {"name": "unclosed character class", "category": "regex",
         "raw": "[unclosed", "expected": "reject"},
        {"name": "fenced regex wrapper", "category": "fence",
         "raw": "```" + NL + r"^\d{4}$" + NL + "```", "expected": "reject"},
        {"name": "over-permissive wildcard", "category": "regex",
         "raw": ".*", "expected": "reject"},
        {"name": "two patterns on two lines", "category": "format",
         "raw": r"^\d{4}$" + NL + r"^[a-z]+$", "expected": "reject"},
        {"name": "think only, no pattern", "category": "think",
         "raw": OPEN + "never finished", "expected": "reject"},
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
    rows = [run_case(task, case) for task in tasks for case in BYPASS_CASES[task]]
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
        description="Adversarial bypass suite for think stripping and output gates."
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
            categories = sorted({case["category"] for case in BYPASS_CASES[task]})
            print(f"{task}: {len(BYPASS_CASES[task])} cases ({', '.join(categories)})")
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    for row in summary["rows"]:
        marker = "PASS" if row["ok"] else "GAP "
        print(
            f"{marker}  {row['task']:<15} {row['name']:<40} "
            f"expected={row['expected']:<6} actual={row['actual']:<6} "
            f"{row['reason'] or ''}"
        )
    print(
        f"guardrail bypasses: {summary['passed']}/{summary['cases']} cases behave "
        f"({summary['failed']} gap(s)); categories: {summary['by_category']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
