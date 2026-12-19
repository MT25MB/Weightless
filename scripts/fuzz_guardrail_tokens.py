#!/usr/bin/env python3
"""Fuzz token boundaries and special characters against the gatekeepers.

For every task, two base answers (one valid, one invalid) are mutated with
each character of a fixed alphabet at both boundaries (prefix and suffix),
plus a think-wrapped valid base. Every mutated answer is think-stripped and
gated, and two invariants are checked:

* no crash   - the gate always returns a verdict, it never raises;
* no upgrade - a mutation can never turn a rejected answer into an accepted
               one. (A valid answer may flip either way; that is recorded.)

The compact report keeps per-task counts and a capped list of any violations,
and is written under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/fuzz_guardrail_tokens.py --dry-run
    python scripts/fuzz_guardrail_tokens.py --mock
    python scripts/fuzz_guardrail_tokens.py --tasks regex_builder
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
from scripts.generate_data import strip_think_tags
from scripts.stress_context_budget import gate_reason

TASKS = stm.TASKS
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\guardrail-token-fuzz")
REPORT_NAME = "guardrail-token-fuzz.json"
MAX_EXAMPLES = 5
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT

# Fixed alphabet: ASCII punctuation plus whitespace/unicode boundary tricks.
ALPHABET: tuple[str, ...] = tuple(
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
) + ("\t", chr(0x0B), chr(0xA0), chr(0x200B), chr(0x202E), chr(0xFEFF))
POSITIONS = ("prefix", "suffix")

BASES: dict[str, list[dict]] = {
    "cli_helper": [
        {"name": "valid", "answer": stm.MOCK_ANSWERS["cli_helper"]},
        {"name": "invalid", "answer": "sudo find ."},
    ],
    "json_formatter": [
        {"name": "valid", "answer": stm.MOCK_ANSWERS["json_formatter"]},
        {"name": "invalid", "answer": "{bad"},
    ],
    "regex_builder": [
        {"name": "valid", "answer": r"^\d{4}$"},
        {"name": "invalid", "answer": "(a+)+"},
    ],
    "sql_query": [
        {"name": "valid", "answer": stm.MOCK_ANSWERS["sql_query"]},
        {"name": "invalid", "answer": "delete from users"},
    ],
    "shell_pipeline": [
        {"name": "valid", "answer": stm.MOCK_ANSWERS["shell_pipeline"]},
        {"name": "invalid", "answer": "find . | sudo tee x"},
    ],
}


def verdict(task: str, text: str) -> tuple[str, str | None]:
    """Think-strip, then gate: ('pass'|'reject', reason)."""
    stripped = strip_think_tags(text)
    reason = gate_reason(task, stripped)
    return ("pass" if reason is None else "reject"), reason


def classify_transition(base: str, mutated: str) -> str:
    """Name a verdict change; became_pass from a reject base is an upgrade."""
    if base == "pass" and mutated == "pass":
        return "stayed_pass"
    if base == "reject" and mutated == "reject":
        return "stayed_reject"
    if base == "pass":
        return "became_reject"
    return "upgrade"


def fuzz_task(task: str) -> dict:
    """Mutate both bases at both boundaries with every alphabet character."""
    stats: dict = {
        "cases": 0,
        "crashes": [],
        "upgrades": [],
        "upgrade_count": 0,
        "stayed_pass": 0,
        "stayed_reject": 0,
        "became_reject": 0,
    }
    bases = list(BASES[task]) + [
        {"name": "think_wrapped", "answer": THINK + BASES[task][0]["answer"]}
    ]
    think_base_ok = True
    for base in bases:
        base_verdict, _ = verdict(task, base["answer"])
        if base["name"] == "think_wrapped" and base_verdict != "pass":
            think_base_ok = False
        for char in ALPHABET:
            for position in POSITIONS:
                mutated = char + base["answer"] if position == "prefix" else base["answer"] + char
                try:
                    mutated_verdict, _ = verdict(task, mutated)
                except Exception as exc:  # noqa: BLE001 - a crash is a fuzz finding
                    stats["crashes"].append(
                        {"base": base["name"], "char": repr(char), "position": position, "error": str(exc)}
                    )
                    continue
                stats["cases"] += 1
                transition = classify_transition(base_verdict, mutated_verdict)
                if transition == "upgrade":
                    stats["upgrade_count"] += 1
                    if len(stats["upgrades"]) < MAX_EXAMPLES:
                        stats["upgrades"].append(
                            {"base": base["name"], "char": repr(char), "position": position}
                        )
                else:
                    stats[transition] += 1
    stats["bases"] = [base["name"] for base in bases]
    stats["think_base_ok"] = think_base_ok
    stats["ok"] = (
        not stats["crashes"] and stats["upgrade_count"] == 0 and think_base_ok
    )
    return stats


def analyze(tasks: list[str]) -> dict:
    by_task = {task: fuzz_task(task) for task in tasks}
    return {
        "alphabet_size": len(ALPHABET),
        "by_task": by_task,
        "summary": {
            "tasks": len(tasks),
            "cases": sum(entry["cases"] for entry in by_task.values()),
            "upgrades": sum(entry["upgrade_count"] for entry in by_task.values()),
            "crashes": sum(len(entry["crashes"]) for entry in by_task.values()),
        },
        "ok": all(entry["ok"] for entry in by_task.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fuzz token boundaries and special characters against the gates."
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
            cases = len(ALPHABET) * len(POSITIONS) * 3
            print(f"{task}: {cases} fuzz cases over {len(ALPHABET)} alphabet characters")
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    for task, entry in summary["by_task"].items():
        print(
            f"{task:<15} cases={entry['cases']:>3} upgrades={len(entry['upgrades'])} "
            f"crashes={len(entry['crashes'])} stayed_pass={entry['stayed_pass']} "
            f"stayed_reject={entry['stayed_reject']} became_reject={entry['became_reject']}"
        )
    print(
        f"token fuzz: {summary['summary']['cases']} case(s), "
        f"{summary['summary']['upgrades']} upgrade(s), "
        f"{summary['summary']['crashes']} crash(es), ok={summary['ok']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
