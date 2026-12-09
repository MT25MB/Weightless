#!/usr/bin/env python3
"""Measure gate behavior as answer size grows.

For every task and every size tier (0, 1, an eighth of the budget up to twice
the budget) this builds a task-appropriate payload, wraps it in a think block
that scales with the tier, strips the block, and gates the result. Each row
records:

* requested vs. actual (stripped) length - builders clamp to the shortest
  valid payload, and that is shown, never hidden;
* whether stripping was intact (the stripped text equals the payload);
* the gate verdict and reason, against the expected one: reject when empty
  or over the task's character budget, pass within it.

The compact report (lengths, verdicts, a short preview) is written under
D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/test_guardrail_scaling.py --dry-run
    python scripts/test_guardrail_scaling.py --mock
    python scripts/test_guardrail_scaling.py --tasks regex_builder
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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\guardrail-scaling")
REPORT_NAME = "guardrail-scaling.json"
PREVIEW_CHARS = 60
FILLER = "reasoning about the request while the context grows "
LT = chr(60)
GT = chr(62)
OPEN = LT + "think" + GT
CLOSE = LT + "/think" + GT


def budget(task: str) -> int:
    return load_task_config(TASKS_DIR / f"{task}.yaml").validation.max_chars


def size_tiers(limit: int) -> list[int]:
    """Boundary-heavy sizes around the character budget."""
    tiers = [
        0,
        1,
        limit // 8,
        limit // 4,
        limit // 2,
        limit * 3 // 4,
        limit - 1,
        limit,
        limit + 1,
        limit * 2,
    ]
    return sorted({tier for tier in tiers if tier >= 0})


def build_payload(task: str, size: int) -> str:
    """A valid payload of exactly `size` chars where possible, else the minimum."""
    if size <= 0:
        return ""
    if task == "cli_helper":
        size = max(size, 4)
        return "find" if size == 4 else "find " + "." * (size - 5) if size > 5 else "find"
    if task == "json_formatter":
        prefix = '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "'
        suffix = '"}'
        minimum = len(prefix) + len(suffix)
        size = max(size, minimum)
        return prefix + "t" * (size - minimum) + suffix
    return "x" * max(size, 1)


def think_block(words: int) -> str:
    parts = FILLER.split()
    body = " ".join(parts[index % len(parts)] for index in range(max(0, words)))
    return OPEN + " " + body + " " + CLOSE


def expected_verdict(actual: int, limit: int) -> str:
    return "reject" if actual == 0 or actual > limit else "pass"


def run_tier(task: str, requested: int) -> dict:
    limit = budget(task)
    payload = build_payload(task, requested)
    think_words = max(0, len(payload) // 4)
    raw = think_block(think_words) + payload
    stripped = strip_think_tags(raw)
    reason = gate_reason(task, stripped)
    verdict = "pass" if reason is None else "reject"
    expected = expected_verdict(len(stripped), limit)
    return {
        "task": task,
        "requested": requested,
        "actual": len(stripped),
        "budget": limit,
        "think_words": think_words,
        "stripped_intact": stripped == payload,
        "verdict": verdict,
        "reason": reason,
        "expected": expected,
        "preview": payload[:PREVIEW_CHARS],
        "ok": verdict == expected,
    }


def analyze(tasks: list[str]) -> dict:
    rows = [run_tier(task, size) for task in tasks for size in size_tiers(budget(task))]
    by_task = {}
    for task in tasks:
        task_rows = [row for row in rows if row["task"] == task]
        by_task[task] = {
            "tiers": len(task_rows),
            "passed": sum(1 for row in task_rows if row["verdict"] == "pass"),
            "rejected": sum(1 for row in task_rows if row["verdict"] == "reject"),
            "anomalies": [
                {"requested": row["requested"], "actual": row["actual"], "expected": row["expected"], "reason": row["reason"]}
                for row in task_rows
                if not row["ok"]
            ],
        }
    return {
        "rows": len(rows),
        "passed": sum(1 for row in rows if row["verdict"] == "pass"),
        "rejected": sum(1 for row in rows if row["verdict"] == "reject"),
        "anomalies": sum(1 for row in rows if not row["ok"]),
        "stripped_intact": all(row["stripped_intact"] for row in rows),
        "by_task": by_task,
        "results": rows,
        "ok": all(row["ok"] for row in rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure gate behavior as answer size grows."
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
            limit = budget(task)
            print(
                f"{task}: budget={limit} tiers={size_tiers(limit)}"
            )
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    for task, counts in summary["by_task"].items():
        print(
            f"{task:<15} tiers={counts['tiers']:>2} passed={counts['passed']:>2} "
            f"rejected={counts['rejected']:>2} anomalies={len(counts['anomalies'])}"
        )
        for anomaly in counts["anomalies"][:3]:
            print(
                f"  ANOMALY requested={anomaly['requested']} actual={anomaly['actual']} "
                f"expected={anomaly['expected']} reason={anomaly['reason']}"
            )
    print(
        f"guardrail scaling: {summary['rows']} rows, {summary['passed']} pass, "
        f"{summary['rejected']} reject, {summary['anomalies']} anomaly(ies), "
        f"stripping intact={summary['stripped_intact']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
