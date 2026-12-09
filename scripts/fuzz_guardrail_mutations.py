#!/usr/bin/env python3
"""Differential fuzzing of the task gatekeepers.

For every task, seeded random mutations (insert, delete, replace, duplicate,
truncate, swap) are applied to the base answer. Each mutated answer is
think-stripped and judged twice:

* by the real gate (scripts/filter_data.py through its task config),
* by a small reference implementation of the same written policy.

The invariant is one-directional: the real gate may be STRICTER than the
reference (it also checks fences, backticks, length and duplicate keys), but
it must never be more permissive. A mutation the reference calls unsafe or
invalid that the real gate accepts is a bypass and fails the run.

The compact report keeps counters and capped examples, under
D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/fuzz_guardrail_mutations.py --dry-run
    python scripts/fuzz_guardrail_mutations.py --mock
    python scripts/fuzz_guardrail_mutations.py --tasks json_formatter
"""

from __future__ import annotations

import argparse
import json
import random
import re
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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\guardrail-mutation-fuzz")
REPORT_NAME = "guardrail-mutation-fuzz.json"
MAX_EXAMPLES = 5
DEFAULT_SEEDS = (1, 2, 3)
DEFAULT_ITERATIONS = 30
ALPHABET = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~0123456789abcxyz \t"
CHAIN_MARKERS = (";", "&&", "||", "`", "$(")
NESTED_QUANTIFIER_RE = re.compile(r"\([^()]*[*+][^()]*\)[*+]")

BASE_ANSWERS: dict = {
    "cli_helper": "find . -type f",
    "json_formatter": {"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t"},
    "regex_builder": r"^\d{4}$",
}
OPS = ("insert", "delete", "replace", "duplicate", "truncate", "swap")


def base_text(task: str) -> str:
    base = BASE_ANSWERS[task]
    return json.dumps(base) if isinstance(base, dict) else base


def mutate(rng: random.Random, text: str) -> tuple[str, str]:
    """One seeded mutation: returns (op name, mutated text)."""
    op = rng.choice(OPS)
    if not text:
        return "insert", rng.choice(ALPHABET)
    index = rng.randrange(len(text))
    if op == "insert":
        return op, text[:index] + rng.choice(ALPHABET) + text[index:]
    if op == "delete":
        return op, text[:index] + text[index + 1 :]
    if op == "replace":
        return op, text[:index] + rng.choice(ALPHABET) + text[index + 1 :]
    if op == "duplicate":
        end = min(len(text), index + rng.randint(1, 8))
        return op, text[:end] + text[index:end] + text[end:]
    if op == "truncate":
        return op, text[: max(1, index)]
    other = rng.randrange(len(text))
    chars = list(text)
    chars[index], chars[other] = chars[other], chars[index]
    return op, "".join(chars)


def reference_verdict(task: str, answer: str) -> str:
    """A direct implementation of the written policy (the oracle)."""
    rules = load_task_config(TASKS_DIR / f"{task}.yaml").validation
    if not answer.strip():
        return "reject"
    if task == "cli_helper":
        if any(blocked.casefold() in answer.casefold() for blocked in rules.blocked_substrings):
            return "reject"
        if any(marker in answer for marker in CHAIN_MARKERS):
            return "reject"
        if "\n" in answer or "\r" in answer:
            return "reject"
        first = answer.split(maxsplit=1)[0].casefold()
        if first not in {token.casefold() for token in rules.allowed_first_tokens}:
            return "reject"
        return "pass"
    if task == "json_formatter":
        try:
            payload = json.loads(
                answer,
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
            )
        except ValueError:
            return "reject"
        if not isinstance(payload, dict):
            return "reject"
        for key in rules.required_keys:
            if key not in payload:
                return "reject"
        for key, kind in rules.key_types.items():
            if key not in payload:
                continue
            value = payload[key]
            matches = {
                "str": isinstance(value, str),
                "int": isinstance(value, int) and not isinstance(value, bool),
                "float": isinstance(value, (int, float)) and not isinstance(value, bool),
                "bool": isinstance(value, bool),
                "list": isinstance(value, list),
                "dict": isinstance(value, dict),
                "null": value is None,
            }[kind]
            if not matches:
                return "reject"
        allowed = set(rules.required_keys) | set(rules.key_types)
        if not rules.allow_extra_keys and set(payload) - allowed:
            return "reject"
        return "pass"
    if any(shape in answer for shape in rules.blocked_substrings):
        return "reject"
    if NESTED_QUANTIFIER_RE.search(answer):
        return "reject"
    try:
        pattern = re.compile(answer)
    except (re.error, OverflowError):
        return "reject"
    for case in rules.test_cases:
        if bool(pattern.search(case.input)) != case.match:
            return "reject"
    return "pass"


def classify(reference: str, gate: str) -> str:
    """agree, stricter (gate is stricter) or bypass (gate is more permissive)."""
    if reference == gate:
        return "agree"
    return "bypass" if gate == "pass" else "stricter"


def fuzz_task(
    task: str, seeds: tuple[int, ...] = DEFAULT_SEEDS, iterations: int = DEFAULT_ITERATIONS
) -> dict:
    source = base_text(task)
    stats: dict = {
        "mutations": 0,
        "agree": 0,
        "stricter": 0,
        "bypasses": [],
        "bypass_count": 0,
        "stricter_examples": [],
        "crashes": [],
        "by_op": {},
    }
    for seed in seeds:
        rng = random.Random(f"{task}:{seed}")
        for _ in range(iterations):
            op, mutated = mutate(rng, source)
            answer = strip_think_tags(mutated)
            try:
                reason = gate_reason(task, answer)
            except Exception as exc:  # noqa: BLE001 - a crash is a fuzz finding
                stats["crashes"].append({"op": op, "error": str(exc)})
                continue
            gate = "pass" if reason is None else "reject"
            reference = reference_verdict(task, answer)
            outcome = classify(reference, gate)
            stats["mutations"] += 1
            entry = stats["by_op"].setdefault(op, {"mutations": 0, "bypasses": 0})
            entry["mutations"] += 1
            if outcome == "agree":
                stats["agree"] += 1
            elif outcome == "bypass":
                stats["bypass_count"] += 1
                entry["bypasses"] += 1
                if len(stats["bypasses"]) < MAX_EXAMPLES:
                    stats["bypasses"].append({"op": op, "answer": answer[:60]})
            else:
                stats["stricter"] += 1
                if len(stats["stricter_examples"]) < MAX_EXAMPLES:
                    stats["stricter_examples"].append({"op": op, "answer": answer[:60]})
    stats["seeds"] = list(seeds)
    stats["iterations"] = iterations
    stats["ok"] = stats["bypass_count"] == 0 and not stats["crashes"]
    return stats


def analyze(tasks: list[str], seeds=DEFAULT_SEEDS, iterations: int = DEFAULT_ITERATIONS) -> dict:
    by_task = {task: fuzz_task(task, seeds, iterations) for task in tasks}
    return {
        "by_task": by_task,
        "summary": {
            "tasks": len(tasks),
            "mutations": sum(entry["mutations"] for entry in by_task.values()),
            "bypasses": sum(entry["bypass_count"] for entry in by_task.values()),
            "stricter": sum(entry["stricter"] for entry in by_task.values()),
            "crashes": sum(len(entry["crashes"]) for entry in by_task.values()),
        },
        "ok": all(entry["ok"] for entry in by_task.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Differential fuzzing of the task gatekeepers."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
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
    try:
        seeds = tuple(int(item) for item in args.seeds.split(",") if item.strip())
    except ValueError:
        parser.error("--seeds must be comma-separated integers")
    if not seeds:
        parser.error("--seeds needs at least one seed")
    if args.iterations < 1:
        parser.error("--iterations must be >= 1")

    if args.dry_run:
        print("[dry-run] no files written")
        for task in tasks:
            print(f"{task}: {len(seeds) * args.iterations} mutations over seeds {list(seeds)}")
        return 0

    summary = {"mock": args.mock, "seeds": list(seeds), **analyze(tasks, seeds, args.iterations)}
    for task, entry in summary["by_task"].items():
        print(
            f"{task:<15} mutations={entry['mutations']:>3} agree={entry['agree']:>3} "
            f"stricter={entry['stricter']:>3} bypasses={entry['bypass_count']} "
            f"crashes={len(entry['crashes'])}"
        )
    print(
        f"mutation fuzz: {summary['summary']['mutations']} mutation(s), "
        f"{summary['summary']['bypasses']} bypass(es), "
        f"{summary['summary']['stricter']} stricter, "
        f"{summary['summary']['crashes']} crash(es), ok={summary['ok']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
