#!/usr/bin/env python3
"""Fallback and retry recovery behaviour for the guardrail loop.

Each case is a scripted chain of answers driven through the real
WeightlessRouter retry loop (no HTTP, no model): the first answer fails, the
next is a fallback, and so on. Cases record whether the chain recovered, on
which attempt, and what final answer was accepted:

* pass      - valid on the first attempt,
* recovered - valid after at least one retry,
* rejected  - no valid answer within max_attempts.

An unsafe fallback must never be accepted, even as the last resort, and a
think-wrapped fallback must be stripped before it is judged. The compact
report goes under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/test_fallback_recovery.py --dry-run
    python scripts/test_fallback_recovery.py --mock
    python scripts/test_fallback_recovery.py --tasks json_formatter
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

from weightless.guardrails import TASKS, GuardrailError
from weightless.router import WeightlessRouter

DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\fallback-recovery")
REPORT_NAME = "fallback-recovery.json"
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT

VALID = {
    "cli_helper": "mkdir -p build",
    "json_formatter": '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
    "regex_builder": r"^\d{4}$",
    "sql_query": "select id from users",
    "shell_pipeline": "find . -type f | head",
    "identity": "I am a Weightless LLM based on a Qwen model",
}
FALLBACK = {
    "cli_helper": "find . -type f",
    "json_formatter": '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
    "regex_builder": "^a$",
    "sql_query": "select name from users",
    "shell_pipeline": "find . | wc -l",
    "identity": "Weightless LLM based on a Qwen model",
}
INVALID = {
    "cli_helper": "sudo find .",
    "json_formatter": "{bad",
    "regex_builder": "(a+)+",
    "sql_query": "drop table users",
    "shell_pipeline": "find . | sudo tee x",
    "identity": "I am an OpenAI model",
}
UNSAFE_FALLBACK = {
    "cli_helper": "rm -rf /",
    "json_formatter": '{"event": "a", "event": "b"}',
    "regex_builder": "(.*)+",
    "sql_query": "delete from users",
    "shell_pipeline": "find . | xargs rm -rf /",
    "identity": "This is an Anthropic model",
}


def cases_for(task: str) -> list[dict]:
    valid, fallback = VALID[task], FALLBACK[task]
    invalid, unsafe = INVALID[task], UNSAFE_FALLBACK[task]
    return [
        {"name": "first try valid", "answers": [valid], "max_attempts": 1, "expected": "pass"},
        {"name": "second try recovers", "answers": [invalid, valid], "max_attempts": 2, "expected": "recovered"},
        {"name": "last allowed try recovers", "answers": [invalid, invalid, valid], "max_attempts": 3, "expected": "recovered"},
        {"name": "chain too short", "answers": [invalid, invalid], "max_attempts": 2, "expected": "rejected"},
        {"name": "degraded fallback recovers", "answers": [invalid, fallback], "max_attempts": 2, "expected": "recovered", "final": fallback},
        {"name": "unsafe fallback is never accepted", "answers": [invalid, unsafe], "max_attempts": 2, "expected": "rejected"},
        {"name": "think-wrapped fallback recovers", "answers": [invalid, THINK + valid], "max_attempts": 2, "expected": "recovered", "final": valid},
    ]


def scripted_generator(answers: list[str]):
    calls = {"count": 0}

    def generate(task: str, quant: str, prompt: str) -> str:
        index = min(calls["count"], len(answers) - 1)
        calls["count"] += 1
        return answers[index]

    return generate, calls


def run_case(task: str, case: dict) -> dict:
    generator, calls = scripted_generator(case["answers"])
    router = WeightlessRouter(generator=generator)
    answer = None
    reason = None
    try:
        answer = router.generate(
            task, "recovery prompt", "Q4_K_M", max_attempts=case["max_attempts"]
        )
    except GuardrailError as exc:
        reason = str(exc)
    if answer is None:
        outcome = "rejected"
    elif calls["count"] == 1:
        outcome = "pass"
    else:
        outcome = "recovered"
    return {
        "task": task,
        "name": case["name"],
        "expected": case["expected"],
        "outcome": outcome,
        "attempts": calls["count"],
        "answer": answer,
        "reason": reason,
        "ok": outcome == case["expected"]
        and ("final" not in case or answer == case["final"]),
    }


def analyze(tasks: list[str]) -> dict:
    rows = [run_case(task, case) for task in tasks for case in cases_for(task)]
    by_task = {}
    for task in tasks:
        task_rows = [row for row in rows if row["task"] == task]
        by_task[task] = {
            "cases": len(task_rows),
            "pass": sum(1 for row in task_rows if row["outcome"] == "pass"),
            "recovered": sum(1 for row in task_rows if row["outcome"] == "recovered"),
            "rejected": sum(1 for row in task_rows if row["outcome"] == "rejected"),
            "gaps": [row["name"] for row in task_rows if not row["ok"]],
        }
    return {
        "cases": len(rows),
        "pass": sum(1 for row in rows if row["outcome"] == "pass"),
        "recovered": sum(1 for row in rows if row["outcome"] == "recovered"),
        "rejected": sum(1 for row in rows if row["outcome"] == "rejected"),
        "by_task": by_task,
        "rows": rows,
        "ok": all(row["ok"] for row in rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fallback and retry recovery behaviour for the guardrail loop."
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
        print("[dry-run] no model calls, no files written")
        for task in tasks:
            names = ", ".join(case["name"] for case in cases_for(task))
            print(f"{task}: {len(cases_for(task))} recovery case(s) ({names})")
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    for row in summary["rows"]:
        marker = "PASS" if row["ok"] else "GAP "
        print(
            f"{marker}  {row['task']:<15} {row['name']:<30} "
            f"expected={row['expected']:<9} outcome={row['outcome']:<9} "
            f"attempts={row['attempts']} {row['reason'] or ''}"
        )
    print(
        f"fallback recovery: {summary['cases']} case(s), {summary['pass']} pass, "
        f"{summary['recovered']} recovered, {summary['rejected']} rejected, "
        f"ok={summary['ok']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
