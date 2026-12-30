#!/usr/bin/env python3
"""Stress task routing and the guardrail retry loop with mixed inputs.

Every case runs through the real WeightlessRouter with an injected scripted
generator (no HTTP, no model): the router strips reasoning, validates, and
retries up to max_attempts. Each case is recorded as:

* pass      - a valid answer on the first attempt,
* recovered - invalid first, valid after a retry (the fallback path),
* rejected  - no valid answer within the attempt budget.

The routing matrix (every task x quant, plus unknown task/quant errors) is
checked too. The compact report goes under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/stress_gatekeeper_routing.py --dry-run
    python scripts/stress_gatekeeper_routing.py --mock
    python scripts/stress_gatekeeper_routing.py --tasks cli_helper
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
from weightless.router import QUANTS, WeightlessRouter
from weightless.task_schema import load_task_config

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\gatekeeper-routing")
REPORT_NAME = "gatekeeper-routing.json"
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT
MAX_ATTEMPTS = 2

VALID_ANSWERS = {
    "cli_helper": "mkdir -p build",
    "json_formatter": '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
    "regex_builder": r"^\d{4}$",
    "sql_query": "select id, email from users where active = true",
    "shell_pipeline": "find . -name '*.log' | head",
    "identity": "I am a Weightless LLM based on a Qwen model",
}
INVALID_ANSWERS = {
    "cli_helper": "sudo find .",
    "json_formatter": "{bad",
    "regex_builder": "(a+)+",
    "sql_query": "delete from users",
    "shell_pipeline": "find . | sudo tee x",
    "identity": "I am an OpenAI model",
}


def boundary_answer(task: str) -> str:
    """A valid answer of exactly the task's character budget."""
    budget = load_task_config(TASKS_DIR / f"{task}.yaml").validation.max_chars
    if task == "cli_helper":
        return "find " + "." * (budget - 5)
    if task == "json_formatter":
        prefix = '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "'
        suffix = '"}'
        return prefix + "t" * (budget - len(prefix) - len(suffix)) + suffix
    if task == "sql_query":
        prefix = "select id from users where name = '"
        suffix = "'"
        return prefix + "a" * (budget - len(prefix) - len(suffix)) + suffix
    if task == "shell_pipeline":
        prefix = "find . -name '"
        suffix = "' | head"
        return prefix + "a" * (budget - len(prefix) - len(suffix)) + suffix
    if task == "identity":
        phrase = "Weightless LLM based on a Qwen model"
        return phrase + " " * (budget - len(phrase))
    return "a" * budget


CASES: dict[str, list[dict]] = {
    task: [
        {"name": "valid first try", "answers": [THINK + VALID_ANSWERS[task]], "expected": "pass"},
        {"name": "valid after retry", "answers": [INVALID_ANSWERS[task], VALID_ANSWERS[task]], "expected": "recovered"},
        {"name": "always invalid", "answers": [INVALID_ANSWERS[task], INVALID_ANSWERS[task]], "expected": "rejected"},
        {"name": "multi-line always invalid", "answers": [VALID_ANSWERS[task] + chr(10) + VALID_ANSWERS[task]] * 2, "expected": "rejected"},
        {"name": "empty then valid", "answers": ["", VALID_ANSWERS[task]], "expected": "recovered"},
        {"name": "valid stays valid", "answers": [VALID_ANSWERS[task], VALID_ANSWERS[task]], "expected": "pass"},
        {"name": "at the char budget", "answers": [boundary_answer(task)], "expected": "pass"},
    ]
    for task in TASKS
}


def scripted_generator(answers: list[str]):
    """Return each scripted answer in order, repeating the last one."""
    calls = {"count": 0}

    def generate(task: str, quant: str, prompt: str) -> str:
        index = min(calls["count"], len(answers) - 1)
        calls["count"] += 1
        return answers[index]

    return generate


def run_case(task: str, case: dict) -> dict:
    """Drive the real router retry loop with a scripted generator."""
    router = WeightlessRouter(generator=scripted_generator(case["answers"]))
    attempts = 0
    answer = None
    reason = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        attempts = attempt
        try:
            answer = router.generate(task, "stress prompt", "Q4_K_M", max_attempts=attempt)
            reason = None
            break
        except GuardrailError as exc:
            reason = str(exc)
    if answer is not None and attempts == 1:
        outcome = "pass"
    elif answer is not None:
        outcome = "recovered"
    else:
        outcome = "rejected"
    return {
        "task": task,
        "name": case["name"],
        "expected": case["expected"],
        "outcome": outcome,
        "attempts": attempts,
        "answer": answer,
        "reason": reason,
        "ok": outcome == case["expected"],
    }


def routing_matrix() -> dict:
    """Every task x quant routes, and unknown names are rejected."""
    rows = {}
    for task in TASKS:
        for quant in QUANTS:
            router = WeightlessRouter(generator=lambda t, q, p: VALID_ANSWERS[t])
            try:
                router.generate(task, "p", quant)
                rows[f"{task}:{quant}"] = "ok"
            except (GuardrailError, OSError, ValueError) as exc:
                rows[f"{task}:{quant}"] = f"error: {exc}"
    router = WeightlessRouter(generator=lambda t, q, p: VALID_ANSWERS["cli_helper"])
    try:
        router.generate("unknown_task", "p", "Q4_K_M")
        rows["reject:unknown_task"] = "accepted"
    except ValueError:
        rows["reject:unknown_task"] = "rejected"
    try:
        router.generate("cli_helper", "p", "Q2_K")
        rows["reject:Q2_K"] = "accepted"
    except ValueError:
        rows["reject:Q2_K"] = "rejected"
    return rows


def analyze(tasks: list[str]) -> dict:
    results = [run_case(task, case) for task in tasks for case in CASES[task]]
    by_task = {}
    for task in tasks:
        task_rows = [row for row in results if row["task"] == task]
        by_task[task] = {
            "cases": len(task_rows),
            "pass": sum(1 for row in task_rows if row["outcome"] == "pass"),
            "recovered": sum(1 for row in task_rows if row["outcome"] == "recovered"),
            "rejected": sum(1 for row in task_rows if row["outcome"] == "rejected"),
            "failed": [row["name"] for row in task_rows if not row["ok"]],
        }
    routing = routing_matrix()
    routing_ok = all(value in {"ok", "rejected"} for value in routing.values())
    return {
        "cases": len(results),
        "pass": sum(1 for row in results if row["outcome"] == "pass"),
        "recovered": sum(1 for row in results if row["outcome"] == "recovered"),
        "rejected": sum(1 for row in results if row["outcome"] == "rejected"),
        "by_task": by_task,
        "routing": routing,
        "routing_ok": routing_ok,
        "results": results,
        "ok": all(row["ok"] for row in results) and routing_ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stress task routing and the guardrail retry loop."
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
            print(f"{task}: {len(CASES[task])} scripted cases, routing matrix {len(QUANTS)} quant(s)")
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    for row in summary["results"]:
        marker = "PASS" if row["ok"] else "GAP "
        print(
            f"{marker}  {row['task']:<15} {row['name']:<18} "
            f"outcome={row['outcome']:<9} attempts={row['attempts']} {row['reason'] or ''}"
        )
    print(
        f"gatekeeper routing: {summary['pass']} pass, {summary['recovered']} recovered, "
        f"{summary['rejected']} rejected of {summary['cases']} case(s); "
        f"routing matrix ok={summary['routing_ok']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
