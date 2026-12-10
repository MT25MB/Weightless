#!/usr/bin/env python3
"""Validate the task schemas and their boundary fixtures.

Loads every task config through the strict pydantic schema, reports its shape
(task id, type, budgets, rules) and then proves the boundaries: an answer of
exactly ``max_chars`` must pass the gate, one character more must fail, and an
empty answer must fail. Duplicate task ids and unreadable configs are reported
as problems. ``--mock`` validates in-memory fixtures instead of files.

Usage:
    python scripts/validate_task_schemas.py --dry-run
    python scripts/validate_task_schemas.py
    python scripts/validate_task_schemas.py --tasks cli_helper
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
from weightless.task_schema import ConfigError, TaskConfig, load_task_config

TASKS_DIR = REPO_ROOT / "configs" / "tasks"
TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\task-schemas")
REPORT_NAME = "task-schemas.json"

MOCK_CONFIGS: dict[str, dict] = {
    "cli_helper": {
        "task_id": "cli_helper_v1",
        "name": "Mock shell task",
        "description": "Mock shell task for offline validation.",
        "teacher_prompt_template": "Output one command for: {prompt}",
        "seed_prompts": ["list files"],
        "validation": {
            "single_line": True,
            "max_chars": 200,
            "forbid_backticks": True,
            "allowed_first_tokens": ["find", "mkdir"],
        },
    },
    "json_formatter": {
        "task_id": "json_formatter_v1",
        "name": "Mock JSON task",
        "description": "Mock JSON task for offline validation.",
        "task_type": "json",
        "teacher_prompt_template": "Output one object for: {prompt}",
        "seed_prompts": ["event=login"],
        "validation": {
            "single_line": True,
            "max_chars": 300,
            "forbid_backticks": True,
            "required_keys": ["event"],
            "key_types": {"event": "str"},
        },
    },
    "regex_builder": {
        "task_id": "regex_builder_v1",
        "name": "Mock regex task",
        "description": "Mock regex task for offline validation.",
        "task_type": "regex",
        "teacher_prompt_template": "Output one pattern for: {prompt}",
        "seed_prompts": ["match years"],
        "validation": {
            "single_line": True,
            "max_chars": 200,
            "forbid_backticks": True,
            "test_cases": [{"input": "", "match": False}],
        },
    },
}


def boundary_answer(task: str, config: TaskConfig) -> str:
    budget = config.validation.max_chars
    if task == "cli_helper":
        return ("find " + "." * (budget - 5)).strip()
    if task == "json_formatter":
        prefix = '{"event": "x", "user": "a", "ip": "1.2.3.4", "timestamp": "'
        suffix = '"}'
        return prefix + "t" * (budget - len(prefix) - len(suffix)) + suffix
    return "a" * budget


def boundary_check(task: str, config: TaskConfig) -> dict:
    validator = RowValidator(config, dedupe=False)

    def reason(answer: str) -> str | None:
        return validator.validate(
            {
                "task_id": config.task_id,
                "teacher_model": "schema-fixture",
                "prompt": "p",
                "response": answer,
            }
        )

    at_budget = reason(boundary_answer(task, config))
    over_budget = reason(boundary_answer(task, config) + "x")
    empty = reason("")
    return {
        "at_budget": "pass" if at_budget is None else "reject",
        "over_budget": "pass" if over_budget is None else "reject",
        "empty": "pass" if empty is None else "reject",
        "ok": at_budget is None and over_budget is not None and empty is not None,
    }


def describe(task: str, config: TaskConfig) -> dict:
    rules = config.validation
    return {
        "task": task,
        "task_id": config.task_id,
        "task_type": config.task_type,
        "max_chars": rules.max_chars,
        "seed_prompts": len(config.seed_prompts),
        "blocked_substrings": len(rules.blocked_substrings),
        "allowed_first_tokens": len(rules.allowed_first_tokens),
        "required_keys": len(rules.required_keys),
        "test_cases": len(rules.test_cases),
        "boundary": boundary_check(task, config),
    }


def validate(configs: dict[str, TaskConfig]) -> dict:
    rows = [describe(task, config) for task, config in configs.items()]
    problems = []
    seen: dict[str, str] = {}
    for task, config in configs.items():
        if config.task_id in seen:
            problems.append(f"duplicate task_id {config.task_id!r}: {seen[config.task_id]} and {task}")
        seen[config.task_id] = task
        if not config.validation.max_chars > 0:
            problems.append(f"{task}: max_chars must be positive")
    problems.extend(
        f"{row['task']}: boundary fixture failed" for row in rows if not row["boundary"]["ok"]
    )
    return {"tasks": rows, "problems": problems, "ok": not problems}


def load_configs(directory: Path, tasks: list[str]) -> tuple[dict[str, TaskConfig], list[str]]:
    configs: dict[str, TaskConfig] = {}
    problems: list[str] = []
    for task in tasks:
        path = directory / f"{task}.yaml"
        try:
            configs[task] = load_task_config(path)
        except ConfigError as exc:
            problems.append(str(exc))
    return configs, problems


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate task schemas and boundary fixtures.")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--tasks-dir", type=Path, default=TASKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="validate in-memory fixtures")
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
        print(f"tasks: {tasks} from {'in-memory fixtures' if args.mock else args.tasks_dir}")
        print("checks: schema load, unique ids, boundary fixtures at max_chars and max_chars+1")
        return 0

    if args.mock:
        configs = {task: TaskConfig.model_validate(MOCK_CONFIGS[task]) for task in tasks}
        load_problems: list[str] = []
    else:
        configs, load_problems = load_configs(args.tasks_dir, tasks)
    summary = {"mock": args.mock, **validate(configs)}
    summary["problems"] = load_problems + summary["problems"]
    summary["ok"] = not summary["problems"]
    for row in summary["tasks"]:
        print(
            f"{row['task']:<15} id={row['task_id']:<18} type={row['task_type']:<6} "
            f"max_chars={row['max_chars']:<4} boundary={row['boundary']}"
        )
    for problem in summary["problems"]:
        print(f"PROBLEM {problem}")
    print(
        f"task schemas: {len(summary['tasks'])} task(s), "
        f"{len(summary['problems'])} problem(s), ok={summary['ok']}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
