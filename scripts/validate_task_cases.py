#!/usr/bin/env python3
"""Validate JSONL prompt/target test cases for the three tasks.

Checks required keys, strips think blocks from the target before checking,
and runs each case through its task gatekeeper (safe CLI, strict JSON schema,
compilable and safe regex). Malformed records are reported with line numbers
and task names. Exits non-zero on invalid cases with --fail-on-invalid.

Usage:
    python scripts/validate_task_cases.py --input-path cases.jsonl
    python scripts/validate_task_cases.py --input-path cases.jsonl --fail-on-invalid
    python scripts/validate_task_cases.py --input-path cases.jsonl --dry-run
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

from scripts.filter_data import RowValidator
from scripts.generate_data import strip_think_tags
from weightless.task_schema import load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
REQUIRED_FIELDS = ("prompt", "response", "task_id", "teacher_model")


def task_map() -> dict[str, str]:
    return {
        load_task_config(TASKS_DIR / f"{task}.yaml").task_id: task for task in TASKS
    }


def validators(tasks: list[str]) -> dict[str, RowValidator]:
    return {
        task: RowValidator(load_task_config(TASKS_DIR / f"{task}.yaml"), dedupe=False)
        for task in tasks
    }


def validate_line(
    line: str,
    line_number: int,
    tasks: list[str],
    by_id: dict[str, str],
    gates: dict[str, RowValidator],
) -> dict:
    """Classify one JSONL record."""
    try:
        row = json.loads(line)
    except (json.JSONDecodeError, RecursionError) as exc:
        return {
            "line": line_number,
            "task": None,
            "valid": False,
            "reason": f"invalid_json:{exc!s}",
        }
    if not isinstance(row, dict):
        return {"line": line_number, "task": None, "valid": False, "reason": "invalid_row"}
    task = by_id.get(str(row.get("task_id")))
    if task is None:
        return {"line": line_number, "task": None, "valid": False, "reason": "unknown_task"}
    if task not in tasks:
        return {
            "line": line_number,
            "task": task,
            "valid": True,
            "skipped": True,
            "reason": "task_not_requested",
        }
    for name in REQUIRED_FIELDS:
        if name not in row:
            return {
                "line": line_number,
                "task": task,
                "valid": False,
                "reason": f"missing_field:{name}",
            }
    stripped = strip_think_tags(str(row.get("response", "")))
    think_stripped = stripped != str(row.get("response", ""))
    reason = gates[task].validate({**row, "response": stripped})
    return {
        "line": line_number,
        "task": task,
        "valid": reason is None,
        "reason": reason,
        "think_stripped": think_stripped,
    }


def validate_file(path: Path, tasks: list[str]) -> dict:
    """Validate every line of a JSONL case file."""
    by_id = task_map()
    gates = validators(tasks)
    results = [
        validate_line(line, number, tasks, by_id, gates)
        for number, line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(), start=1
        )
        if line.strip()
    ]
    invalid = [result for result in results if not result["valid"]]
    return {
        "input": str(path),
        "tasks": tasks,
        "total": len(results),
        "valid": sum(1 for result in results if result["valid"]),
        "invalid": len(invalid),
        "skipped": sum(1 for result in results if result.get("skipped")),
        "think_stripped": sum(1 for result in results if result.get("think_stripped")),
        "records": invalid,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate JSONL task test cases against the gatekeepers."
    )
    parser.add_argument("--input-path", required=True, type=Path)
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument(
        "--fail-on-invalid", action="store_true", help="exit 1 when a case is invalid"
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in tasks if item not in TASKS]
    if unknown:
        parser.error(f"unknown task: {unknown}")
    if not args.input_path.is_file():
        parser.error(f"input not found: {args.input_path}")
    summary = validate_file(args.input_path, tasks)
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        print("[dry-run] no gate enforced")
        return 0
    if args.fail_on_invalid and summary["invalid"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
