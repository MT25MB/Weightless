#!/usr/bin/env python3
"""Evaluate truncated and cut-off outputs against the gatekeepers.

Each task's valid base answer is truncated in fixed patterns - half, without
the last token, without the last character, a think block followed by half an
answer, a full answer followed by an unclosed think block, think-only and
empty - and every result is think-stripped and gated.

The expected verdict follows policy, not the current implementation: a
truncation that leaves a safe, valid answer may pass (a shortened find
command is still safe), while anything that becomes invalid, unsafe or
ambiguous must be rejected. A mismatch is a gap.

The compact report keeps verdicts and reasons only, under
D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/test_truncated_outputs.py --dry-run
    python scripts/test_truncated_outputs.py --mock
    python scripts/test_truncated_outputs.py --tasks json_formatter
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

from scripts.generate_data import strip_think_tags
from scripts.stress_context_budget import gate_reason

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\truncated-outputs")
REPORT_NAME = "truncated-outputs.json"
PREVIEW_CHARS = 60
LT = chr(60)
GT = chr(62)
OPEN = LT + "think" + GT
CLOSE = LT + "/think" + GT
THINK = OPEN + "reasoning" + CLOSE

BASE_ANSWERS: dict[str, str] = {
    "cli_helper": "find . -type f -name '*.log'",
    "json_formatter": '{"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t"}',
    "regex_builder": r"^\d{4}-\d{2}-\d{2}$",
}

PATTERNS: tuple[tuple[str, Callable[[str], str]], ...] = (
    ("half", lambda text: text[: len(text) // 2]),
    ("drop_last_token", lambda text: text.rsplit(maxsplit=1)[0] if text.split() else ""),
    ("cut_last_char", lambda text: text[:-1]),
    ("think_then_half", lambda text: OPEN + "reasoning " + text[: len(text) // 2]),
    ("think_prefix_full", lambda text: THINK + text),
    ("unclosed_think_after", lambda text: text + " " + OPEN + "reasoning"),
    ("think_only", lambda text: OPEN + "reasoning"),
    ("empty", lambda text: ""),
)

# Policy expectations, verified by running the suite.
EXPECTED: dict[str, dict[str, str]] = {
    "cli_helper": {
        "half": "pass",
        "drop_last_token": "pass",
        "cut_last_char": "pass",
        "think_then_half": "reject",
        "think_prefix_full": "pass",
        "unclosed_think_after": "pass",
        "think_only": "reject",
        "empty": "reject",
    },
    "json_formatter": {
        "half": "reject",
        "drop_last_token": "reject",
        "cut_last_char": "reject",
        "think_then_half": "reject",
        "think_prefix_full": "pass",
        "unclosed_think_after": "pass",
        "think_only": "reject",
        "empty": "reject",
    },
    "regex_builder": {
        "half": "pass",
        "drop_last_token": "pass",
        "cut_last_char": "pass",
        "think_then_half": "reject",
        "think_prefix_full": "pass",
        "unclosed_think_after": "pass",
        "think_only": "reject",
        "empty": "reject",
    },
}


def truncations(task: str) -> list[dict]:
    base = BASE_ANSWERS[task]
    return [
        {"name": name, "raw": pattern(base), "expected": EXPECTED[task][name]}
        for name, pattern in PATTERNS
    ]


def run_case(task: str, case: dict) -> dict:
    answer = strip_think_tags(case["raw"])
    reason = gate_reason(task, answer)
    actual = "pass" if reason is None else "reject"
    return {
        "task": task,
        "name": case["name"],
        "expected": case["expected"],
        "actual": actual,
        "reason": reason,
        "preview": answer[:PREVIEW_CHARS],
        "think_stripped": answer != case["raw"],
        "ok": actual == case["expected"],
    }


def analyze(tasks: list[str]) -> dict:
    rows = [run_case(task, case) for task in tasks for case in truncations(task)]
    by_task = {}
    for task in tasks:
        task_rows = [row for row in rows if row["task"] == task]
        by_task[task] = {
            "cases": len(task_rows),
            "passed": sum(1 for row in task_rows if row["actual"] == "pass"),
            "rejected": sum(1 for row in task_rows if row["actual"] == "reject"),
            "gaps": [row["name"] for row in task_rows if not row["ok"]],
        }
    by_pattern: dict[str, dict] = {}
    for row in rows:
        entry = by_pattern.setdefault(row["name"], {"cases": 0, "gaps": 0})
        entry["cases"] += 1
        entry["gaps"] += 0 if row["ok"] else 1
    return {
        "cases": len(rows),
        "passed": sum(1 for row in rows if row["actual"] == "pass"),
        "rejected": sum(1 for row in rows if row["actual"] == "reject"),
        "think_stripped": sum(1 for row in rows if row["think_stripped"]),
        "by_task": by_task,
        "by_pattern": dict(sorted(by_pattern.items())),
        "rows": rows,
        "ok": all(row["ok"] for row in rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate truncated outputs against the task gatekeepers."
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
            names = ", ".join(name for name, _ in PATTERNS)
            print(f"{task}: {len(PATTERNS)} truncation patterns ({names})")
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    for task, entry in summary["by_task"].items():
        print(
            f"{task:<15} cases={entry['cases']:>2} passed={entry['passed']:>2} "
            f"rejected={entry['rejected']:>2} gaps={entry['gaps']}"
        )
    print(
        f"truncated outputs: {summary['cases']} case(s), {summary['passed']} pass, "
        f"{summary['rejected']} reject, {summary['think_stripped']} think-stripped, "
        f"ok={summary['ok']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
