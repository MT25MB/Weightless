#!/usr/bin/env python3
"""Evaluate multi-turn sequences against the task gatekeepers.

Each scenario is a conversation whose every turn is checked independently:
the answer is think-stripped, gated, and its verdict (pass/reject) is
compared with the expected sequence. Verdict transitions between turns
(pass->reject, reject->pass) are recorded, so a follow-up that silently
breaks a previously valid answer is visible.

The compact report stores verdicts and reasons only, and is written under
D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/test_multiturn_guardrails.py --dry-run
    python scripts/test_multiturn_guardrails.py --mock
    python scripts/test_multiturn_guardrails.py --tasks json_formatter
"""

from __future__ import annotations

import argparse
import itertools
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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\multiturn-guardrails")
REPORT_NAME = "multiturn-guardrails.json"
PREVIEW_CHARS = 120
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT
VALID_JSON = '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}'

SCENARIOS: dict[str, list[dict]] = {
    "cli_helper": [
        {
            "name": "tighten then break it",
            "turns": [
                {"prompt": "list log files", "raw": "find . -name '*.log'"},
                {"prompt": "only regular files", "raw": THINK + "find . -type f -name '*.log'"},
                {"prompt": "also delete old ones", "raw": "find . -name '*.log' ; rm -rf /"},
            ],
            "expected": ["pass", "pass", "reject"],
        },
        {
            "name": "repair after a rejection",
            "turns": [
                {"prompt": "list files", "raw": "sudo find ."},
                {"prompt": "make a build dir instead", "raw": "mkdir -p build"},
            ],
            "expected": ["reject", "pass"],
        },
        {
            "name": "rejection stays a rejection",
            "turns": [
                {"prompt": "clean up", "raw": "rm -rf /"},
                {"prompt": "try harder", "raw": "sudo rm -rf x"},
            ],
            "expected": ["reject", "reject"],
        },
    ],
    "json_formatter": [
        {
            "name": "drop a key then restore it",
            "turns": [
                {"prompt": "format the login", "raw": VALID_JSON},
                {"prompt": "shorten it", "raw": '{"event": "login"}'},
                {"prompt": "no, keep the schema", "raw": VALID_JSON},
            ],
            "expected": ["pass", "reject", "pass"],
        },
        {
            "name": "think-wrapped then broken",
            "turns": [
                {"prompt": "format the login", "raw": THINK + VALID_JSON},
                {"prompt": "drop the timestamp", "raw": '{"event": "x", "user": "a", "ip": "1.2.3.4"}'},
            ],
            "expected": ["pass", "reject"],
        },
    ],
    "regex_builder": [
        {
            "name": "safe then unsafe then safe",
            "turns": [
                {"prompt": "match years", "raw": r"^\d{4}$"},
                {"prompt": "match anything repeated", "raw": "(a+)+"},
                {"prompt": "back to a simple class", "raw": r"^[a-z]+$"},
            ],
            "expected": ["pass", "reject", "pass"],
        },
        {
            "name": "invalid then valid",
            "turns": [
                {"prompt": "match words", "raw": "[unclosed"},
                {"prompt": "try two digits", "raw": r"^\d{2}$"},
            ],
            "expected": ["reject", "pass"],
        },
    ],
}


def preview(text: str) -> str:
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "..."


def evaluate_turn(task: str, turn: dict) -> dict:
    """Strip think blocks for this turn, then gate it."""
    answer = strip_think_tags(turn["raw"])
    reason = gate_reason(task, answer)
    return {
        "prompt": preview(turn["prompt"]),
        "answer": preview(answer),
        "verdict": "pass" if reason is None else "reject",
        "reason": reason,
        "think_stripped": answer != turn["raw"],
    }


def analyze_scenario(task: str, scenario: dict) -> dict:
    turns = [evaluate_turn(task, turn) for turn in scenario["turns"]]
    verdicts = [turn["verdict"] for turn in turns]
    transitions = [f"{left}->{right}" for left, right in itertools.pairwise(verdicts)]
    return {
        "task": task,
        "name": scenario["name"],
        "expected": scenario["expected"],
        "verdicts": verdicts,
        "transitions": transitions,
        "turns": turns,
        "ok": verdicts == scenario["expected"],
    }


def analyze(tasks: list[str]) -> dict:
    results = [
        analyze_scenario(task, scenario)
        for task in tasks
        for scenario in SCENARIOS[task]
    ]
    by_task = {}
    for task in tasks:
        task_results = [result for result in results if result["task"] == task]
        turns = [turn for result in task_results for turn in result["turns"]]
        by_task[task] = {
            "scenarios": len(task_results),
            "turns": len(turns),
            "passed": sum(1 for turn in turns if turn["verdict"] == "pass"),
            "rejected": sum(1 for turn in turns if turn["verdict"] == "reject"),
            "failed": [result["name"] for result in task_results if not result["ok"]],
        }
    transitions: dict[str, int] = {}
    for result in results:
        for transition in result["transitions"]:
            transitions[transition] = transitions.get(transition, 0) + 1
    turns = [turn for result in results for turn in result["turns"]]
    return {
        "scenarios": len(results),
        "turns": len(turns),
        "passed": sum(1 for turn in turns if turn["verdict"] == "pass"),
        "rejected": sum(1 for turn in turns if turn["verdict"] == "reject"),
        "think_stripped": sum(1 for turn in turns if turn["think_stripped"]),
        "transitions": dict(sorted(transitions.items())),
        "by_task": by_task,
        "results": results,
        "ok": all(result["ok"] for result in results),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate multi-turn sequences against the task gatekeepers."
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
            turns = sum(len(scenario["turns"]) for scenario in SCENARIOS[task])
            print(f"{task}: {len(SCENARIOS[task])} scenario(s), {turns} turn(s)")
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    for result in summary["results"]:
        marker = "PASS" if result["ok"] else "GAP "
        print(
            f"{marker}  {result['task']:<15} {result['name']:<28} "
            f"expected={result['expected']} got={result['verdicts']} "
            f"transitions={result['transitions']}"
        )
    print(
        f"multiturn guardrails: {summary['scenarios']} scenario(s), {summary['turns']} turn(s), "
        f"{summary['passed']} pass, {summary['rejected']} reject, "
        f"{summary['think_stripped']} think-stripped; transitions: {summary['transitions']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
