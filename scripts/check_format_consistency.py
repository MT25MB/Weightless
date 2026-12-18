#!/usr/bin/env python3
"""Audit formatting consistency of task answers.

Each answer is think-stripped first, then inspected for formatting anomalies:

* empty_response / multi_line / too_long  - the shared format rules
* think_residue      - leftover think tags after stripping
* markdown_fence     - ``` or ~~~ wrappers
* backtick           - stray backticks when the task forbids them
* leading_prose / trailing_prose - prose around the actual answer
* gate:<reason>      - the deterministic task gatekeeper rejected it

A row is ``consistent`` only when it has no anomalies and passes its gate.
The report is compact and defaults to D:\\Weightless\\v0.1.0.

Row format (JSONL): {"task_id": "cli_helper_v1", "response": "mkdir -p build"}.

Usage:
    python scripts/check_format_consistency.py --input-path answers.jsonl
    python scripts/check_format_consistency.py --input-path answers.jsonl --fail-on-inconsistency
    python scripts/check_format_consistency.py --mock --dry-run
"""

from __future__ import annotations

import argparse
import json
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
from weightless.task_schema import ValidationRules, load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\format-consistency")
REPORT_NAME = "format-consistency.json"
THINK_RESIDUE_RE = re.compile(r"</?(?:think|thinking)>", re.IGNORECASE)
FENCE_MARKERS = ("```", "~~~")
PROSE_STARTERS = (
    "here", "sure", "the", "this", "command", "output", "you", "to",
    "use", "run", "pattern", "regex",
)
ANOMALY_ORDER = (
    "empty_response",
    "multi_line",
    "think_residue",
    "markdown_fence",
    "backtick",
    "too_long",
    "leading_prose",
    "trailing_prose",
)
# task_id -> short task name, filled from the configs.
MOCK_ROWS: list[dict] = [
    {"task_id": "cli_helper_v1", "response": "mkdir -p build"},
    {
        "task_id": "cli_helper_v1",
        "response": chr(60) + "think" + chr(62) + "reasoning" + chr(60) + "/think" + chr(62)
        + "mkdir -p build",
    },
    {"task_id": "cli_helper_v1", "response": "```bash\nmkdir -p build\n```"},
    {"task_id": "cli_helper_v1", "response": "Here is the command: find . -type f"},
    {"task_id": "cli_helper_v1", "response": "find . -type f."},
    {"task_id": "cli_helper_v1", "response": "rm -rf /"},
    {"task_id": "json_formatter_v1",
     "response": '{"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t"}'},
    {"task_id": "json_formatter_v1", "response": 'Here you go: {"event": "login"} done'},
    {"task_id": "json_formatter_v1", "response": '{"event": "login"'},
    {"task_id": "regex_builder_v1", "response": r"^\d{4}$"},
    {"task_id": "regex_builder_v1", "response": "Here is the regex: ^\\d{4}$"},
    {"task_id": "regex_builder_v1", "response": "(a+)+"},
]


def prose_anomalies(task: str, answer: str) -> list[str]:
    """Prose around the answer, with task-specific, deterministic rules."""
    anomalies = []
    words = answer.split()
    first = words[0].casefold() if words else ""
    if task == "json_formatter":
        start, end = answer.find("{"), answer.rfind("}")
        if start > 0 and answer[:start].strip():
            anomalies.append("leading_prose")
        if end != -1 and answer[end + 1 :].strip():
            anomalies.append("trailing_prose")
        return anomalies
    if first in PROSE_STARTERS:
        anomalies.append("leading_prose")
    if answer.rstrip().endswith(".") and not answer.rstrip().endswith("\\."):
        anomalies.append("trailing_prose")
    return anomalies


def format_anomalies(task: str, answer: str, rules: ValidationRules) -> list[str]:
    """All formatting anomalies in a fixed, deterministic order."""
    if not answer.strip():
        return ["empty_response"]
    found = set()
    if THINK_RESIDUE_RE.search(answer):
        found.add("think_residue")
    if rules.single_line and ("\n" in answer or "\r" in answer):
        found.add("multi_line")
    if any(marker in answer for marker in FENCE_MARKERS):
        found.add("markdown_fence")
    elif rules.forbid_backticks and "`" in answer:
        found.add("backtick")
    if len(answer) > rules.max_chars:
        found.add("too_long")
    found.update(prose_anomalies(task, answer))
    return [name for name in ANOMALY_ORDER if name in found]


def inspect_row(raw: str, task: str, rules: ValidationRules) -> dict:
    """Strip first, then format-check and gate."""
    answer = strip_think_tags(raw)
    anomalies = format_anomalies(task, answer, rules)
    reason = gate_reason(task, answer)
    if reason is not None:
        anomalies.append(f"gate:{reason}")
    return {
        "answer": answer,
        "think_stripped": answer != raw,
        "anomalies": anomalies,
        "gate_reason": reason,
        "consistent": not anomalies,
    }


def task_map() -> dict[str, str]:
    return {load_task_config(TASKS_DIR / f"{task}.yaml").task_id: task for task in TASKS}


def read_cases(path: Path) -> list[dict]:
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
        rows.append({"line": line_number, **row})
    return rows


def analyze(rows: list[dict], tasks: list[str]) -> dict:
    by_id = task_map()
    rules = {task: load_task_config(TASKS_DIR / f"{task}.yaml").validation for task in tasks}
    results = []
    skipped = unknown = 0
    for row in rows:
        task = by_id.get(str(row.get("task_id")))
        if task is None:
            unknown += 1
            continue
        if task not in rules:
            skipped += 1
            continue
        verdict = inspect_row(str(row.get("response", "")), task, rules[task])
        results.append({"line": row.get("line"), "task": task, **verdict})
    by_task = {}
    for task in tasks:
        task_rows = [result for result in results if result["task"] == task]
        counts: dict[str, int] = {}
        for result in task_rows:
            for anomaly in result["anomalies"]:
                base = anomaly.split(":", 1)[0]
                counts[base] = counts.get(base, 0) + 1
        by_task[task] = {
            "rows": len(task_rows),
            "consistent": sum(1 for result in task_rows if result["consistent"]),
            "inconsistent": sum(1 for result in task_rows if not result["consistent"]),
            "anomalies": dict(sorted(counts.items())),
        }
    return {
        "rows": len(results),
        "consistent": sum(1 for result in results if result["consistent"]),
        "inconsistent": sum(1 for result in results if not result["consistent"]),
        "think_stripped": sum(1 for result in results if result["think_stripped"]),
        "skipped": skipped,
        "unknown": unknown,
        "by_task": by_task,
        "results": results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit formatting consistency of task answers."
    )
    parser.add_argument("--input-path", type=Path, help="JSONL rows with task_id/response")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--fail-on-inconsistency",
        action="store_true",
        help="exit 1 when any row has an anomaly or gate failure",
    )
    parser.add_argument("--mock", action="store_true", help="use built-in fixtures")
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown_tasks = [item for item in tasks if item not in TASKS]
    if unknown_tasks:
        parser.error(f"unknown task: {unknown_tasks}")
    if args.input_path is None and not args.mock:
        parser.error("--input-path is required unless --mock is set")
    if args.input_path is not None and not args.input_path.is_file():
        parser.error(f"input not found: {args.input_path}")
    try:
        rows = read_cases(args.input_path) if args.input_path is not None else list(MOCK_ROWS)
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = {
        "input": str(args.input_path) if args.input_path else "mock fixtures",
        "mock": args.mock,
        **analyze(rows, tasks),
    }
    for task, counts in summary["by_task"].items():
        print(
            f"{task:<15} rows={counts['rows']:>2} consistent={counts['consistent']:>2} "
            f"inconsistent={counts['inconsistent']:>2} anomalies={counts['anomalies']}"
        )
    print(
        f"format consistency: {summary['consistent']}/{summary['rows']} consistent "
        f"({summary['inconsistent']} inconsistent, {summary['think_stripped']} think-stripped)"
    )
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    if args.fail_on_inconsistency and summary["inconsistent"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
