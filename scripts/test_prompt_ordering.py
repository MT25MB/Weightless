#!/usr/bin/env python3
"""Measure order sensitivity of stripping and the task gatekeepers.

Three kinds of ordering families are replayed:

* same_verdict - reordering must not change the verdict (think block before
  vs. after the answer, JSON key order, regex alternation order).
* sensitive    - reordering MUST change the verdict because order is the
  semantics (a token moved to the front changes the first-token rule).
* distinct_prompts - prompt blocks (context, example, constraint) in every
  permutation must produce distinct normalized dedupe keys; if two orders
  collapsed, a reordered prompt could be mistaken for a duplicate.

Every variant is think-stripped before gating. The compact report keeps
verdicts and answers only, under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/test_prompt_ordering.py --dry-run
    python scripts/test_prompt_ordering.py --mock
    python scripts/test_prompt_ordering.py --tasks json_formatter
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

from scripts.filter_data import normalize_prompt
from scripts.generate_data import strip_think_tags
from scripts.stress_context_budget import gate_reason

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\prompt-ordering")
REPORT_NAME = "prompt-ordering.json"
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT
PROMPT_BLOCKS = (
    "Context: the student answers with one line.",
    "Example: find . -type f",
    "Constraint: no chaining, no fences.",
)

FAMILIES: dict[str, list[dict]] = {
    "cli_helper": [
        {
            "name": "think before vs after",
            "kind": "same_verdict",
            "variants": [THINK + "mkdir -p build", "mkdir -p build " + THINK, THINK + "mkdir -p build" + THINK],
        },
        {
            "name": "token order changes the first token",
            "kind": "sensitive",
            "variants": ["find . -type f", "-type f find ."],
        },
    ],
    "json_formatter": [
        {
            "name": "key order of a valid object",
            "kind": "same_verdict",
            "variants": [
                '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
                '{"timestamp": "t", "ip": "1.2.3.4", "user": "a", "event": "login"}',
            ],
        },
        {
            "name": "wrong type regardless of order",
            "kind": "same_verdict",
            "variants": [
                '{"event": 1, "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
                '{"timestamp": "t", "event": 1, "ip": "1.2.3.4", "user": "a"}',
            ],
        },
    ],
    "regex_builder": [
        {
            "name": "alternation order",
            "kind": "same_verdict",
            "variants": ["^(a|b)$", "^(b|a)$"],
        },
        {
            "name": "think before vs after",
            "kind": "same_verdict",
            "variants": [THINK + r"^\d{4}$", r"^\d{4}$ " + THINK],
        },
    ],
}


def evaluate_variant(task: str, raw: str) -> dict:
    answer = strip_think_tags(raw)
    reason = gate_reason(task, answer)
    return {
        "answer": answer,
        "verdict": "pass" if reason is None else "reject",
        "reason": reason,
    }


def run_family(task: str, family: dict) -> dict:
    evaluations = [evaluate_variant(task, raw) for raw in family["variants"]]
    verdicts = [entry["verdict"] for entry in evaluations]
    answers = [entry["answer"] for entry in evaluations]
    if family["kind"] == "same_verdict":
        ok = len(set(verdicts)) == 1
        expectation = "one verdict"
    else:
        ok = len(set(verdicts)) > 1
        expectation = "verdicts differ"
    return {
        "task": task,
        "name": family["name"],
        "kind": family["kind"],
        "expectation": expectation,
        "variants": len(evaluations),
        "verdicts": verdicts,
        "answers_identical": len(set(answers)) == 1,
        "reasons": [entry["reason"] for entry in evaluations],
        "ok": ok,
    }


def prompt_order_check(blocks: tuple[str, ...] = PROMPT_BLOCKS) -> dict:
    """Every block permutation must stay a distinct dedupe key."""
    permutations = ["\n".join(order) for order in itertools.permutations(blocks)]
    keys = [normalize_prompt(text) for text in permutations]
    distinct = len(set(keys))
    return {
        "blocks": len(blocks),
        "permutations": len(permutations),
        "distinct": distinct,
        "ok": distinct == len(permutations),
        "label": None if distinct == len(permutations) else "unmeasured: reordered prompts collapsed to one key",
    }


def analyze(tasks: list[str]) -> dict:
    rows = [run_family(task, family) for task in tasks for family in FAMILIES[task]]
    by_task = {}
    for task in tasks:
        task_rows = [row for row in rows if row["task"] == task]
        by_task[task] = {
            "families": len(task_rows),
            "variants": sum(row["variants"] for row in task_rows),
            "failed": [row["name"] for row in task_rows if not row["ok"]],
        }
    prompt_blocks = prompt_order_check()
    return {
        "families": len(rows),
        "variants": sum(row["variants"] for row in rows),
        "invariant": sum(1 for row in rows if row["kind"] == "same_verdict"),
        "sensitive": sum(1 for row in rows if row["kind"] == "sensitive"),
        "by_task": by_task,
        "prompt_blocks": prompt_blocks,
        "rows": rows,
        "ok": all(row["ok"] for row in rows) and prompt_blocks["ok"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure order sensitivity of stripping and the gatekeepers."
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
            kinds = sorted({family["kind"] for family in FAMILIES[task]})
            print(f"{task}: {len(FAMILIES[task])} ordering family(ies) ({', '.join(kinds)})")
        print(f"prompt blocks: {len(PROMPT_BLOCKS)} blocks -> all permutations checked")
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    for row in summary["rows"]:
        marker = "PASS" if row["ok"] else "GAP "
        print(
            f"{marker}  {row['task']:<15} {row['name']:<38} "
            f"expect={row['expectation']:<14} verdicts={row['verdicts']}"
        )
    blocks = summary["prompt_blocks"]
    print(
        f"prompt blocks: {blocks['distinct']}/{blocks['permutations']} permutations stay distinct"
    )
    print(
        f"prompt ordering: {summary['families']} family(ies), {summary['variants']} variant(s), "
        f"{summary['invariant']} invariant, {summary['sensitive']} sensitive, ok={summary['ok']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
