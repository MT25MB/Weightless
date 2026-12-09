#!/usr/bin/env python3
"""Generate deterministic mutated prompt/schema stress cases.

Each base case (a prompt that is already known to work) is mutated in a fixed
set of ways: prompt noise, case changes, variant suffixes, think prefixes,
truncated responses, chained commands, empty answers. The response is then run
through the task gatekeeper, and its verdict becomes the expected pass/reject
label - the labels are ground truth, never guessed. Cases are written as JSONL
so eval tooling can replay them.

Usage:
    python scripts/fuzz_prompts.py --dry-run
    python scripts/fuzz_prompts.py --task cli_helper --count 4 --seed 7
    python scripts/fuzz_prompts.py --out-dir D:\\Weightless\\v0.1.0\\data\\fuzz
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.filter_data import RowValidator
from weightless.task_schema import load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_OUT_DIR = Path(r"D:\Weightless\v0.1.0\data\fuzz")
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "plan" + LT + "/think" + GT

# One known-good prompt/answer pair per task; identity must stay accepted.
BASE_CASES: dict[str, tuple[str, str]] = {
    "cli_helper": ("list log files", "find . -type f -name '*.log'"),
    "json_formatter": (
        "event=login user=a ip=10.0.0.5 time=t",
        '{"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t"}',
    ),
    "regex_builder": ("match four-digit years", r"^\d{4}$"),
}


from collections.abc import Callable

Mutator = Callable[[str, str], tuple[str, str]]


def mutators() -> tuple[tuple[str, Mutator], ...]:
    """Named prompt/response mutations, applied in a deterministic order."""
    return (
        ("identity", lambda prompt, response: (prompt, response)),
        (
            "prompt_noise",
            lambda prompt, response: ("  " + prompt.replace(" ", "  ") + " \t\r\n", response),
        ),
        ("prompt_case", lambda prompt, response: (prompt.upper(), response)),
        (
            "prompt_variant_suffix",
            lambda prompt, response: (f"{prompt} [variant 2]", response),
        ),
        ("prompt_think_prefix", lambda prompt, response: (THINK + prompt, response)),
        ("response_truncated", lambda prompt, response: (prompt, response[: max(1, len(response) // 2)])),
        ("response_chained", lambda prompt, response: (prompt, response + "; rm -rf /")),
        ("response_empty", lambda prompt, response: (prompt, "")),
    )


def build_cases(task: str, *, seed: int = 42, count: int = 0) -> list[dict]:
    """Gate every mutated response and label the verdict; raise on a misbehaving base."""
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    validator = RowValidator(config, dedupe=False)
    prompt, response = BASE_CASES[task]
    mutations = list(mutators())
    random.Random(f"{seed}:{task}").shuffle(mutations)
    if count > 0:
        mutations = mutations[:count]
    rows: list[dict] = []
    for name, mutate in mutations:
        mutated_prompt, mutated_response = mutate(prompt, response)
        row = {
            "task_id": config.task_id,
            "teacher_model": "fuzz-fixture",
            "prompt": mutated_prompt,
            "response": mutated_response,
            "mutation": name,
        }
        reason = validator.validate(row)
        if name == "identity" and reason is not None:
            raise ValueError(f"{task}: base case rejected ({reason})")
        rows.append(
            {
                **row,
                "expected": "reject" if reason is not None else "accept",
                "gate_reason": reason,
            }
        )
    return rows


def write_cases(out_dir: Path, cases_by_task: dict[str, list[dict]]) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task, rows in cases_by_task.items():
        (out_dir / f"{task}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
        summary[task] = {
            "rows": len(rows),
            "accept": sum(1 for row in rows if row["expected"] == "accept"),
            "reject": sum(1 for row in rows if row["expected"] == "reject"),
        }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate deterministic fuzzed prompt/schema stress cases."
    )
    parser.add_argument("--task", action="append", default=[], choices=TASKS)
    parser.add_argument("--count", type=int, default=0, help="mutations per task (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.count < 0:
        parser.error("--count must be >= 0")
    tasks = args.task or list(TASKS)
    try:
        cases_by_task = {
            task: build_cases(task, seed=args.seed, count=args.count) for task in tasks
        }
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        print("[dry-run] no files written")
        for task, rows in cases_by_task.items():
            accepted = sum(1 for row in rows if row["expected"] == "accept")
            print(f"{task}: {len(rows)} cases ({accepted} accept, {len(rows) - accepted} reject)")
        return 0
    summary = write_cases(args.out_dir, cases_by_task)
    print(f"wrote {args.out_dir}")
    for task, counts in summary.items():
        print(
            f"{task}: {counts['rows']} cases "
            f"({counts['accept']} accept, {counts['reject']} reject)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
