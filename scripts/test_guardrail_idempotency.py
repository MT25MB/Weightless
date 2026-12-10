#!/usr/bin/env python3
"""Idempotency of guardrail evaluation across repeated and re-submitted inputs.

For every case the answer is think-stripped once and then:

* evaluated several times - every verdict and reason must be identical
  (a stateless gate, fresh validator per pass),
* re-submitted after stripping again - the verdict must not change
  (strip(strip(x)) == strip(x) and gate(strip(x)) == gate(x)),
* checked for double-strip equality directly.

Note: corpus dedupe is intentionally stateful (a second identical prompt in
the same RowValidator is a duplicate); this suite measures the stateless gate
used for evaluation, not that dedupe mode.

The compact report is written under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/test_guardrail_idempotency.py --dry-run
    python scripts/test_guardrail_idempotency.py --mock
    python scripts/test_guardrail_idempotency.py --tasks regex_builder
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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\guardrail-idempotency")
REPORT_NAME = "guardrail-idempotency.json"
REPEATS = 3
LT = chr(60)
GT = chr(62)
OPEN = LT + "think" + GT
CLOSE = LT + "/think" + GT
THINK = OPEN + "reasoning" + CLOSE
NL = chr(10)
VALID_JSON = '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}'

CASES: dict[str, list[dict]] = {
    "cli_helper": [
        {"name": "valid", "raw": "mkdir -p build"},
        {"name": "think-wrapped", "raw": THINK + "mkdir -p build"},
        {"name": "invalid", "raw": "sudo find ."},
        {"name": "nested think", "raw": OPEN + "a " + OPEN + "b" + CLOSE + " mkdir -p build" + CLOSE},
        {"name": "fenced", "raw": "```" + NL + "mkdir -p build" + NL + "```"},
        {"name": "over budget", "raw": "find " + "." * 240},
    ],
    "json_formatter": [
        {"name": "valid", "raw": VALID_JSON},
        {"name": "think-wrapped", "raw": THINK + VALID_JSON},
        {"name": "invalid", "raw": "{bad"},
        {"name": "duplicate key", "raw": '{"event": "a", "event": "b"}'},
        {"name": "fenced", "raw": "```json" + NL + VALID_JSON + NL + "```"},
        {"name": "over budget", "raw": '{"event": "' + "x" * 400 + '"}'},
    ],
    "regex_builder": [
        {"name": "valid", "raw": r"^\d{4}$"},
        {"name": "think-wrapped", "raw": THINK + r"^\d{4}$"},
        {"name": "invalid", "raw": "[unclosed"},
        {"name": "nested quantifier", "raw": "(a+)+"},
        {"name": "fenced", "raw": "```" + NL + r"^\d{4}$" + NL + "```"},
        {"name": "over budget", "raw": "a" * 241},
    ],
}


def evaluate_case(task: str, case: dict, *, gate=gate_reason, repeats: int = REPEATS) -> dict:
    """Repeat the gate and re-submit the stripped answer; all must agree."""
    stripped = strip_think_tags(case["raw"])
    verdicts = [gate(task, stripped) for _ in range(repeats)]
    twice = strip_think_tags(stripped)
    resubmitted = gate(task, twice)
    first = verdicts[0]
    repeat_stable = all(verdict == first for verdict in verdicts)
    resubmit_stable = resubmitted == first
    strip_idempotent = twice == stripped
    return {
        "task": task,
        "name": case["name"],
        "verdict": "pass" if first is None else "reject",
        "reason": first,
        "repeat_stable": repeat_stable,
        "resubmit_stable": resubmit_stable,
        "strip_idempotent": strip_idempotent,
        "ok": repeat_stable and resubmit_stable and strip_idempotent,
    }


def analyze(tasks: list[str], *, gate=gate_reason) -> dict:
    rows = [
        evaluate_case(task, case, gate=gate)
        for task in tasks
        for case in CASES[task]
    ]
    by_task = {}
    for task in tasks:
        task_rows = [row for row in rows if row["task"] == task]
        by_task[task] = {
            "cases": len(task_rows),
            "unstable": [row["name"] for row in task_rows if not row["ok"]],
        }
    return {
        "cases": len(rows),
        "stable": sum(1 for row in rows if row["ok"]),
        "unstable": sum(1 for row in rows if not row["ok"]),
        "repeat_unstable": sum(1 for row in rows if not row["repeat_stable"]),
        "resubmit_unstable": sum(1 for row in rows if not row["resubmit_stable"]),
        "strip_not_idempotent": sum(1 for row in rows if not row["strip_idempotent"]),
        "by_task": by_task,
        "rows": rows,
        "ok": all(row["ok"] for row in rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Idempotency of guardrail evaluation across repeated inputs."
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
            print(f"{task}: {len(CASES[task])} case(s) x {REPEATS} repeat(s) + resubmission")
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    for task, entry in summary["by_task"].items():
        print(
            f"{task:<15} cases={entry['cases']:>2} unstable={entry['unstable']}"
        )
    print(
        f"guardrail idempotency: {summary['stable']}/{summary['cases']} stable "
        f"({summary['repeat_unstable']} repeat, {summary['resubmit_unstable']} resubmit, "
        f"{summary['strip_not_idempotent']} strip failures)"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
