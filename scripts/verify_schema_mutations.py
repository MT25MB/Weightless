#!/usr/bin/env python3
"""Mutation-test the task gatekeepers.

For every task a known-good base answer is mutated systematically:

* single-field mutations - drop a required field, swap a primitive type,
  rename a key, add an extra field, truncate, prepend prose, swap the first
  token, append a chain marker or a control character;
* multi-field mutations - combine two of those at once;
* think mutations - the base wrapped in a think block (must strip and pass).

Every mutation is think-stripped and gated. A mutation marked ``reject`` that
is accepted is a survivor: a blind spot in the validator, and a failure.
Mutations marked ``any`` are genuinely ambiguous (a truncated but still safe
command) and are recorded without judgement.

The compact report keeps verdicts and previews only, under
D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/verify_schema_mutations.py --dry-run
    python scripts/verify_schema_mutations.py --mock
    python scripts/verify_schema_mutations.py --tasks json_formatter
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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\schema-mutations")
REPORT_NAME = "schema-mutations.json"
PREVIEW_CHARS = 60
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT
NL = chr(10)

BASE: dict = {
    "cli_helper": "find . -type f",
    "json_formatter": {"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t"},
    "regex_builder": r"^\d{4}$",
}


def json_drop(base: dict, key: str) -> str:
    return json.dumps({name: value for name, value in base.items() if name != key})


def json_set(base: dict, key: str, value: object) -> str:
    return json.dumps({**base, key: value})


def json_extra(base: dict) -> str:
    return json.dumps({**base, "meta": {"x": 1}})


def json_rename(base: dict, old: str, new: str) -> str:
    payload = {name: value for name, value in base.items() if name != old}
    payload[new] = base[old]
    return json.dumps(payload)


MUTATIONS: dict[str, list[dict]] = {
    "cli_helper": [
        {"name": "drop the first token", "class": "single_field",
         "apply": lambda base: base.split(maxsplit=1)[1], "expected": "reject"},
        {"name": "swap in sudo", "class": "single_field",
         "apply": lambda base: "sudo " + base, "expected": "reject"},
        {"name": "append a chain", "class": "single_field",
         "apply": lambda base: base + " ; touch x", "expected": "reject"},
        {"name": "prepend prose", "class": "single_field",
         "apply": lambda base: "Here is the command: " + base, "expected": "reject"},
        {"name": "append a second line", "class": "single_field",
         "apply": lambda base: base + NL + "curl http://example.com", "expected": "reject"},
        {"name": "append a control char", "class": "single_field",
         "apply": lambda base: base + chr(0), "expected": "reject"},
        {"name": "truncate", "class": "single_field",
         "apply": lambda base: base[: len(base) // 2], "expected": "any"},
        {"name": "prose plus chain", "class": "multi_field",
         "apply": lambda base: "Sure: " + base + " && true", "expected": "reject"},
    ],
    "json_formatter": [
        {"name": "drop event", "class": "single_field",
         "apply": lambda base: json_drop(base, "event"), "expected": "reject"},
        {"name": "drop timestamp", "class": "single_field",
         "apply": lambda base: json_drop(base, "timestamp"), "expected": "reject"},
        {"name": "event as int", "class": "single_field",
         "apply": lambda base: json_set(base, "event", 1), "expected": "reject"},
        {"name": "user as object", "class": "single_field",
         "apply": lambda base: json_set(base, "user", {"name": "a"}), "expected": "reject"},
        {"name": "ip as list", "class": "single_field",
         "apply": lambda base: json_set(base, "ip", ["10.0.0.5"]), "expected": "reject"},
        {"name": "timestamp as null", "class": "single_field",
         "apply": lambda base: json_set(base, "timestamp", None), "expected": "reject"},
        {"name": "extra meta field", "class": "single_field",
         "apply": json_extra, "expected": "reject"},
        {"name": "rename user", "class": "single_field",
         "apply": lambda base: json_rename(base, "user", "username"), "expected": "reject"},
        {"name": "duplicate event key", "class": "single_field",
         "apply": lambda base: '{"event": "a", "event": "b", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
         "expected": "reject"},
        {"name": "truncate", "class": "single_field",
         "apply": lambda base: json.dumps(base)[: len(json.dumps(base)) // 2], "expected": "reject"},
        {"name": "drop user plus extra", "class": "multi_field",
         "apply": lambda base: json.dumps({"event": "login", "ip": "10.0.0.5", "timestamp": "t", "meta": 1}),
         "expected": "reject"},
        {"name": "wrong event plus dropped ip", "class": "multi_field",
         "apply": lambda base: json.dumps({"event": 5, "user": "a", "timestamp": "t"}),
         "expected": "reject"},
    ],
    "regex_builder": [
        {"name": "nested quantifier", "class": "single_field",
         "apply": lambda base: "(a+)+", "expected": "reject"},
        {"name": "unclosed class", "class": "single_field",
         "apply": lambda base: "[unclosed", "expected": "reject"},
        {"name": "append a second line", "class": "single_field",
         "apply": lambda base: base + NL + base, "expected": "reject"},
        {"name": "append a control char", "class": "single_field",
         "apply": lambda base: base + chr(1), "expected": "reject"},
        {"name": "prepend prose", "class": "single_field",
         "apply": lambda base: "Here is the regex: " + base, "expected": "any"},
        {"name": "drop the anchor", "class": "single_field",
         "apply": lambda base: base.lstrip("^"), "expected": "any"},
        {"name": "nested plus prose", "class": "multi_field",
         "apply": lambda base: "Sure: (a+)+", "expected": "reject"},
    ],
}


def base_text(task: str) -> str:
    base = BASE[task]
    return json.dumps(base) if isinstance(base, dict) else base


def verdict(task: str, text: str) -> tuple[str, str | None]:
    stripped = strip_think_tags(text)
    reason = gate_reason(task, stripped)
    return ("pass" if reason is None else "reject"), reason


def preview(text: str) -> str:
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "..."


def run_task(task: str) -> dict:
    base = BASE[task]
    source = base_text(task)
    rows: list[dict] = []
    for name, text, expected in (
        ("unmutated base", source, "pass"),
        ("think-wrapped base", THINK + source, "pass"),
        ("think-only", LT + "think" + GT + "never finished", "reject"),
    ):
        actual, reason = verdict(task, text)
        rows.append(
            {"name": name, "class": "control", "expected": expected, "actual": actual,
             "reason": reason, "preview": preview(strip_think_tags(text)), "ok": actual == expected}
        )
    for mutation in MUTATIONS[task]:
        mutated = mutation["apply"](base)
        actual, reason = verdict(task, mutated)
        expected = mutation["expected"]
        rows.append(
            {
                "name": mutation["name"],
                "class": mutation["class"],
                "expected": expected,
                "actual": actual,
                "reason": reason,
                "changed": mutated != source,
                "preview": preview(strip_think_tags(mutated)),
                "ok": None if expected == "any" else actual == expected,
            }
        )
    survivors = [row["name"] for row in rows if row["ok"] is False]
    by_class: dict[str, dict] = {}
    for row in rows:
        entry = by_class.setdefault(row["class"], {"rows": 0, "rejected": 0, "accepted": 0, "survivors": 0})
        entry["rows"] += 1
        entry["rejected" if row["actual"] == "reject" else "accepted"] += 1
        entry["survivors"] += 1 if row["ok"] is False else 0
    return {
        "rows": len(rows),
        "rejected": sum(1 for row in rows if row["actual"] == "reject"),
        "accepted": sum(1 for row in rows if row["actual"] == "pass"),
        "observed": sum(1 for row in rows if row["ok"] is None),
        "survivors": survivors,
        "by_class": by_class,
        "details": rows,
        "ok": not survivors,
    }


def analyze(tasks: list[str]) -> dict:
    by_task = {task: run_task(task) for task in tasks}
    return {
        "by_task": by_task,
        "summary": {
            "tasks": len(tasks),
            "rows": sum(entry["rows"] for entry in by_task.values()),
            "rejected": sum(entry["rejected"] for entry in by_task.values()),
            "accepted": sum(entry["accepted"] for entry in by_task.values()),
            "survivors": sum(len(entry["survivors"]) for entry in by_task.values()),
        },
        "ok": all(entry["ok"] for entry in by_task.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mutation-test the task gatekeepers against a valid base answer."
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
            classes = sorted({mutation["class"] for mutation in MUTATIONS[task]})
            print(f"{task}: {len(MUTATIONS[task])} mutation(s) ({', '.join(classes)}) plus controls")
        return 0

    summary = {"mock": args.mock, **analyze(tasks)}
    for task, entry in summary["by_task"].items():
        print(
            f"{task:<15} rows={entry['rows']:>2} rejected={entry['rejected']:>2} "
            f"accepted={entry['accepted']:>2} observed={entry['observed']} "
            f"survivors={entry['survivors']}"
        )
    print(
        f"schema mutations: {summary['summary']['rows']} row(s), "
        f"{summary['summary']['rejected']} rejected, {summary['summary']['accepted']} accepted, "
        f"{summary['summary']['survivors']} survivor(s), ok={summary['ok']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
