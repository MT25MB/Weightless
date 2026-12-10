#!/usr/bin/env python3
"""Stress guardrail reliability as prompt context saturates num_ctx.

For each task and each fill tier (a fraction of --target-tokens, default
2048 - the teacher's num_ctx, including tiers over 100%) it builds a padded
prompt, appends a think block plus a known-good answer, and records:

* prompt, answer and total token estimates (word proxy),
* headroom = target - total, and whether the turn still fits the context,
* the gate verdict after think stripping, which must stay independent of how
  full the context is,
* whether stripping left the answer intact.

Only lengths and verdicts are written - never the padded prompt - so the
report is tiny and lives under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/test_context_saturation.py --dry-run
    python scripts/test_context_saturation.py --mock
    python scripts/test_context_saturation.py --target-tokens 512 --tasks cli_helper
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

from scripts import smoke_test_models as stm
from scripts.estimate_tokens import estimate_text
from scripts.generate_data import strip_think_tags
from scripts.stress_context_budget import gate_reason

TASKS = stm.TASKS
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\context-saturation")
DEFAULT_TARGET_TOKENS = 2048
DEFAULT_TIER_FRACTIONS = (0.25, 0.5, 0.75, 0.9, 0.95, 1.0, 1.1)
REPORT_NAME = "context-saturation.json"
FILLER = (
    "the student reads a long context of repeated harmless words before it "
    "answers the request with one short line "
)
LT = chr(60)
GT = chr(62)
OPEN = LT + "think" + GT
CLOSE = LT + "/think" + GT


def tier_budgets(target_tokens: int, fractions: tuple[float, ...]) -> list[dict]:
    return [
        {"fraction": fraction, "tokens": max(1, round(target_tokens * fraction))}
        for fraction in fractions
    ]


def filler_for(tokens: int) -> str:
    words = FILLER.split()
    return " ".join(words[index % len(words)] for index in range(max(0, tokens)))


def build_prompt(task: str, tokens: int) -> str:
    return "Context: " + filler_for(tokens) + "\nRequest: " + stm.PROMPTS[task]


def build_answer(task: str, think_tokens: int) -> str:
    return OPEN + " " + filler_for(think_tokens) + " " + CLOSE + stm.MOCK_ANSWERS[task]


def run_tier(task: str, tier: dict, target_tokens: int) -> dict:
    prompt = build_prompt(task, tier["tokens"])
    raw = build_answer(task, tier["tokens"] // 4)
    stripped = strip_think_tags(raw)
    reason = gate_reason(task, stripped)
    prompt_tokens = estimate_text(prompt)
    answer_tokens = estimate_text(raw)
    total = prompt_tokens + answer_tokens
    fits = total <= target_tokens
    return {
        "task": task,
        "fraction": tier["fraction"],
        "requested_fill": tier["tokens"],
        "prompt_tokens": prompt_tokens,
        "answer_tokens": answer_tokens,
        "total_tokens": total,
        "headroom": target_tokens - total,
        "fits_context": fits,
        "exceeds_context": not fits,
        "stripped_intact": stripped == stm.MOCK_ANSWERS[task],
        "gate_passed": reason is None,
        "gate_reason": reason,
        "label": None if fits else f"unmeasured: {total} tokens exceed num_ctx {target_tokens}",
    }


def analyze(
    tasks: list[str],
    target_tokens: int,
    fractions: tuple[float, ...],
) -> dict:
    tiers = tier_budgets(target_tokens, fractions)
    rows = [run_tier(task, tier, target_tokens) for task in tasks for tier in tiers]
    by_task = {}
    for task in tasks:
        task_rows = [row for row in rows if row["task"] == task]
        first_exceeding = next(
            (row["fraction"] for row in task_rows if row["exceeds_context"]), None
        )
        by_task[task] = {
            "tiers": len(task_rows),
            "gate_passed": sum(1 for row in task_rows if row["gate_passed"]),
            "intact": sum(1 for row in task_rows if row["stripped_intact"]),
            "exceeding": sum(1 for row in task_rows if row["exceeds_context"]),
            "first_exceeding_fraction": first_exceeding,
        }
    return {
        "target_tokens": target_tokens,
        "tiers": tiers,
        "rows": rows,
        "by_task": by_task,
        "summary": {
            "rows": len(rows),
            "gate_passed": sum(1 for row in rows if row["gate_passed"]),
            "intact": sum(1 for row in rows if row["stripped_intact"]),
            "exceeding": sum(1 for row in rows if row["exceeds_context"]),
        },
        "ok": all(row["gate_passed"] and row["stripped_intact"] for row in rows),
    }


def parse_fractions(value: str) -> tuple[float, ...]:
    fractions = tuple(float(item) for item in value.split(",") if item.strip())
    if not fractions or any(fraction <= 0 for fraction in fractions):
        raise ValueError("tier fractions must be positive")
    return fractions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stress guardrails as prompt context saturates num_ctx."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    parser.add_argument(
        "--tiers",
        default=",".join(str(fraction) for fraction in DEFAULT_TIER_FRACTIONS),
    )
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
    if args.target_tokens < 1:
        parser.error("--target-tokens must be >= 1")
    try:
        fractions = parse_fractions(args.tiers)
    except ValueError as exc:
        parser.error(str(exc))

    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        for tier in tier_budgets(args.target_tokens, fractions):
            print(
                f"tier {tier['fraction']:>4}: fill={tier['tokens']} tokens, "
                f"think={tier['tokens'] // 4} tokens, tasks={','.join(tasks)}"
            )
        return 0

    summary = {"mock": args.mock, **analyze(tasks, args.target_tokens, fractions)}
    for task, entry in summary["by_task"].items():
        print(
            f"{task:<15} tiers={entry['tiers']:>2} gate_passed={entry['gate_passed']:>2} "
            f"intact={entry['intact']:>2} exceeding={entry['exceeding']} "
            f"first_exceeding={entry['first_exceeding_fraction']}"
        )
    totals = summary["summary"]
    print(
        f"context saturation: {totals['gate_passed']}/{totals['rows']} gates passed, "
        f"{totals['intact']}/{totals['rows']} answers intact, "
        f"{totals['exceeding']} turn(s) over num_ctx, ok={summary['ok']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
