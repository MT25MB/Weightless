#!/usr/bin/env python3
"""Cross-task consistency of the guardrail verdicts.

Each property is a probe answer built per task (empty, whitespace, think-only,
multi-line, fenced, control character, think-wrapped, plain valid, over budget)
with the verdict every task should give. For each property the report records
the verdict per task and whether:

* consistent       - all tasks gave the same verdict,
* matches_expected - that verdict is the declared one.

A task that disagrees with its siblings on a shared rule is the kind of drift
this catches. The compact report goes under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/check_guardrail_consistency.py --dry-run
    python scripts/check_guardrail_consistency.py --mock
    python scripts/check_guardrail_consistency.py --tasks cli_helper,regex_builder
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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\guardrail-consistency")
REPORT_NAME = "guardrail-consistency.json"
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT
NL = chr(10)

VALID = {
    "cli_helper": "mkdir -p build",
    "json_formatter": '{"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t"}',
    "regex_builder": r"^\d{4}$",
}


def over_budget(task: str) -> str:
    budget = load_task_config(TASKS_DIR / f"{task}.yaml").validation.max_chars
    if task == "cli_helper":
        return "find " + "." * budget
    if task == "json_formatter":
        return '{"event": "' + "t" * budget + '"}'
    return "a" * (budget + 1)


PROPERTIES: list[dict] = [
    {"name": "empty answer", "build": lambda task: "", "expected": "reject"},
    {"name": "whitespace only", "build": lambda task: "   ", "expected": "reject"},
    {"name": "think only", "build": lambda task: LT + "think" + GT + "never finished", "expected": "reject"},
    {"name": "multi-line", "build": lambda task: VALID[task] + NL + VALID[task], "expected": "reject"},
    {"name": "fenced", "build": lambda task: "```" + NL + VALID[task] + NL + "```", "expected": "reject"},
    {"name": "control character", "build": lambda task: VALID[task] + chr(1), "expected": "reject"},
    {"name": "think-wrapped", "build": lambda task: THINK + VALID[task], "expected": "pass"},
    {"name": "plain valid", "build": lambda task: VALID[task], "expected": "pass"},
    {"name": "over budget", "build": over_budget, "expected": "reject"},
]


def verdict(task: str, raw: str) -> str:
    """Strip think blocks first, exactly like the pipeline, then gate."""
    reason = gate_reason(task, strip_think_tags(raw))
    return "pass" if reason is None else "reject"


def analyze(tasks: list[str], properties: list[dict] | None = None) -> dict:
    rows = []
    for prop in properties or PROPERTIES:
        verdicts = {task: verdict(task, prop["build"](task)) for task in tasks}
        consistent = len(set(verdicts.values())) == 1
        matches = all(value == prop["expected"] for value in verdicts.values())
        rows.append(
            {
                "property": prop["name"],
                "expected": prop["expected"],
                "verdicts": verdicts,
                "consistent": consistent,
                "matches_expected": matches,
                "ok": consistent and matches,
            }
        )
    problems = []
    for row in rows:
        if not row["consistent"]:
            problems.append(f"{row['property']}: tasks disagree {row['verdicts']}")
        elif not row["matches_expected"]:
            problems.append(
                f"{row['property']}: expected {row['expected']}, got {row['verdicts']}"
            )
    return {"properties": rows, "problems": problems, "ok": not problems}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cross-task consistency of the guardrail verdicts."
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
        for prop in PROPERTIES:
            print(f"property: {prop['name']:<20} expected={prop['expected']} tasks={','.join(tasks)}")
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    for row in summary["properties"]:
        marker = "PASS" if row["ok"] else "GAP "
        print(
            f"{marker}  {row['property']:<20} expected={row['expected']:<6} "
            f"verdicts={row['verdicts']}"
        )
    print(
        f"guardrail consistency: {len(summary['properties'])} property(ies), "
        f"{len(summary['problems'])} problem(s), ok={summary['ok']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
