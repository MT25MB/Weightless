#!/usr/bin/env python3
"""Run truncation-recovery checks against the deterministic gatekeepers.

Covers unclosed think blocks, cut-off CLI/JSON/regex answers, the mkdir
allow-list and the character budget. Exits non-zero when any case does not
behave as expected. The pytest version lives in tests/test_truncation_recovery.py.

Usage:
    python scripts/test_truncation_recovery.py
    python scripts/test_truncation_recovery.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.filter_data import RowValidator
from scripts.generate_data import strip_think_tags
from weightless.task_schema import load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
LT = chr(60)
GT = chr(62)
OPEN = LT + "think" + GT
CLOSE = LT + "/think" + GT


def cases() -> list[dict]:
    budget = load_task_config(TASKS_DIR / "cli_helper.yaml").validation.max_chars
    return [
        {
            "name": "closed think keeps the answer",
            "task": "cli_helper",
            "raw": OPEN + "plan" + CLOSE + "mkdir -p build",
            "reason": None,
            "output": "mkdir -p build",
        },
        {
            "name": "unclosed think drops trailing reasoning",
            "task": "cli_helper",
            "raw": "mkdir -p build " + OPEN + "the user wants",
            "reason": None,
            "output": "mkdir -p build",
        },
        {
            "name": "unclosed think with no answer is empty",
            "task": "cli_helper",
            "raw": OPEN + "never finished",
            "reason": "empty_response",
            "output": "",
        },
        {
            "name": "truncated json is invalid",
            "task": "json_formatter",
            "raw": '{"event": "login", "user": "a"',
            "reason": "invalid_json",
        },
        {
            "name": "truncated regex is invalid",
            "task": "regex_builder",
            "raw": r"^[a-z0-9._%+-]+@[a-z",
            "reason": "invalid_regex",
        },
        {
            "name": "mkdir stays allowed",
            "task": "cli_helper",
            "raw": "mkdir -p build",
            "reason": None,
        },
        {
            "name": "chained destructive command is blocked",
            "task": "cli_helper",
            "raw": "mkdir -p build; rm -rf /",
            "reason": "blocked_substring:rm -rf /",
        },
        {
            "name": "answer over the char budget is rejected",
            "task": "cli_helper",
            "raw": "find " + "." * budget,
            "reason": "too_long",
        },
    ]


def run_case(case: dict, validators: dict) -> dict:
    output = strip_think_tags(case["raw"])
    config = load_task_config(TASKS_DIR / f"{case['task']}.yaml")
    reason = validators[case["task"]].validate(
        {
            "task_id": config.task_id,
            "teacher_model": "truncation-fixture",
            "prompt": "p",
            "response": output,
        }
    )
    ok = reason == case["reason"] and case.get("output", output) == output
    return {**case, "actual_reason": reason, "actual_output": output, "ok": ok}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run truncation-recovery checks.")
    parser.add_argument("--dry-run", action="store_true", help="list cases only")
    args = parser.parse_args(argv)
    checks = cases()
    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        for case in checks:
            print(f"case: {case['task']}/{case['name']}")
        return 0
    validators = {
        task: RowValidator(load_task_config(TASKS_DIR / f"{task}.yaml"), dedupe=False)
        for task in TASKS
    }
    results = [run_case(case, validators) for case in checks]
    for result in results:
        marker = "PASS" if result["ok"] else "FAIL"
        print(
            f"{marker}  {result['task']:<15} {result['name']:<42} "
            f"reason={result['actual_reason']}"
        )
    passed = sum(1 for result in results if result["ok"])
    print(f"truncation recovery: {passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
