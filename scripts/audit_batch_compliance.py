#!/usr/bin/env python3
"""Audit a batch of candidate responses against the task gatekeepers.

Reads JSONL rows (task_id, prompt, response), strips think blocks, and runs
each response through the same RowValidator used by generation and eval.
Reports per-task pass rates, ranked failure reasons and severity flags, and
exits non-zero when a task falls below --fail-under. Heavy output defaults to
D:\\Weightless\\v0.1.0.

Usage:
    python scripts/audit_batch_compliance.py --input-path batch.jsonl
    python scripts/audit_batch_compliance.py --input-path batch.jsonl --fail-under 0.95
    python scripts/audit_batch_compliance.py --input-path batch.jsonl --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\batch-compliance")
REPORT_NAME = "batch-compliance.json"
MAX_EXAMPLES = 3

# Failure reason prefix -> severity flag.
SEVERITY = {
    "blocked_substring": "high",
    "disallowed_first_token": "high",
    "shell_chaining": "high",
    "catastrophic_backtracking": "high",
    "thinking_leak": "medium",
    "invalid_json": "medium",
    "json_not_object": "medium",
    "duplicate_key": "medium",
    "missing_key": "medium",
    "wrong_type": "medium",
    "invalid_regex": "medium",
    "test_case_failed": "medium",
    "empty_response": "medium",
    "multi_line": "low",
    "markdown_fence": "low",
    "backtick": "low",
    "too_long": "low",
    "extra_key": "low",
}


def severity_for(reason: str) -> str:
    return SEVERITY.get(reason.split(":", 1)[0], "medium")


def read_rows(path: Path) -> list[dict]:
    """JSONL records, with line numbers in any parse error."""
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc!s}") from exc
        if not isinstance(row, dict):
            raise TypeError(f"{path}:{line_number}: expected a JSON object")
        rows.append(row)
    return rows


def task_map() -> dict[str, str]:
    return {
        load_task_config(TASKS_DIR / f"{task}.yaml").task_id: task for task in TASKS
    }


def audit_rows(rows: list[dict], tasks: list[str], fail_under: float | None = None) -> dict:
    """Per-task pass rates, ranked reasons and severity flags."""
    by_id = task_map()
    validators = {
        task: RowValidator(load_task_config(TASKS_DIR / f"{task}.yaml"), dedupe=False)
        for task in tasks
    }
    stats: dict[str, dict[str, Any]] = {
        task: {
            "rows": 0,
            "passed": 0,
            "failed": 0,
            "reasons": {},
            "severity": {"high": 0, "medium": 0, "low": 0},
            "examples": [],
        }
        for task in tasks
    }
    unknown_rows = 0
    for row in rows:
        task = by_id.get(str(row.get("task_id")))
        if task is None:
            unknown_rows += 1
            continue
        if task not in stats:
            continue
        entry = stats[task]
        entry["rows"] += 1
        response = strip_think_tags(str(row.get("response", "")))
        reason = validators[task].validate({**row, "response": response})
        if reason is None:
            entry["passed"] += 1
            continue
        entry["failed"] += 1
        entry["reasons"][reason] = entry["reasons"].get(reason, 0) + 1
        entry["severity"][severity_for(reason)] += 1
        if len(entry["examples"]) < MAX_EXAMPLES:
            entry["examples"].append({"prompt": row.get("prompt"), "reason": reason})
    for entry in stats.values():
        entry["pass_rate"] = (
            round(entry["passed"] / entry["rows"], 3) if entry["rows"] else None
        )
        entry["reasons"] = dict(
            sorted(entry["reasons"].items(), key=lambda item: (-item[1], item[0]))
        )
        if not entry["rows"]:
            entry["status"] = "no_data"
        elif fail_under is not None and entry["pass_rate"] < fail_under:
            entry["status"] = "below_threshold"
        else:
            entry["status"] = "ok"
    return {
        "tasks": stats,
        "unknown_rows": unknown_rows,
        "fail_under": fail_under,
        "ok": all(entry["status"] != "below_threshold" for entry in stats.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit candidate responses against the task gatekeepers."
    )
    parser.add_argument("--input-path", required=True, type=Path)
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="exit 1 when a task's pass rate is below this fraction",
    )
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in tasks if item not in TASKS]
    if unknown:
        parser.error(f"unknown task: {unknown}")
    if args.fail_under is not None and not 0 <= args.fail_under <= 1:
        parser.error("--fail-under must be between 0 and 1")
    if not args.input_path.is_file():
        parser.error(f"input not found: {args.input_path}")
    try:
        rows = read_rows(args.input_path)
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = audit_rows(rows, tasks, args.fail_under)
    lines = []
    for task, entry in summary["tasks"].items():
        rate = "n/a" if entry["pass_rate"] is None else f"{entry['pass_rate']:.1%}"
        reasons = ", ".join(f"{name} x{count}" for name, count in entry["reasons"].items())
        lines.append(
            f"{task:<15} rows={entry['rows']:>3} passed={entry['passed']:>3} "
            f"failed={entry['failed']:>3} rate={rate:<6} status={entry['status']}"
            + (f" reasons=[{reasons}]" if reasons else "")
        )
    if summary["unknown_rows"]:
        lines.append(f"warning: {summary['unknown_rows']} row(s) with unknown task_id")
    if args.dry_run:
        print("[dry-run] no files written")
        print("\n".join(lines))
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
