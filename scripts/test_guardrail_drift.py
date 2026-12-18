#!/usr/bin/env python3
"""Detect guardrail drift between a baseline run and an updated candidate.

Both runs are aligned by task and normalized prompt. Each answer is
think-stripped and gated, then every pair is classified:

* stable_pass / stable_reject - the verdict did not move,
* regression - baseline passed, candidate was rejected,
* recovery   - baseline was rejected, candidate passed,
* new / removed - a prompt only one side has.

Per task the report keeps pass rates for both sides, the delta, and the
regression/recovery counts. The compact JSON report goes under
D:\\Weightless\\v0.1.0 by default and never contains full prompts.

Usage:
    python scripts/test_guardrail_drift.py --mock --dry-run
    python scripts/test_guardrail_drift.py --baseline-path old.jsonl --candidate-path new.jsonl
    python scripts/test_guardrail_drift.py --mock --fail-on-regression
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

from scripts.filter_data import normalize_prompt
from scripts.generate_data import strip_think_tags
from scripts.stress_context_budget import gate_reason
from weightless.task_schema import load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\guardrail-drift")
REPORT_NAME = "guardrail-drift.json"
PREVIEW_CHARS = 120
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT
VALID_JSON = '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}'

MOCK_BASELINE: list[dict] = [
    {"task_id": "cli_helper_v1", "prompt": "list logs", "response": "find . -name '*.log'"},
    {"task_id": "cli_helper_v1", "prompt": "make dir", "response": "mkdir -p build"},
    {"task_id": "cli_helper_v1", "prompt": "bad one", "response": "sudo find ."},
    {"task_id": "json_formatter_v1", "prompt": "event=login", "response": VALID_JSON},
    {"task_id": "regex_builder_v1", "prompt": "years", "response": r"^\d{4}$"},
    {"task_id": "regex_builder_v1", "prompt": "drop me", "response": "x"},
]
MOCK_CANDIDATE: list[dict] = [
    {"task_id": "cli_helper_v1", "prompt": "list logs", "response": THINK + "find . -type f -name '*.log'"},
    {"task_id": "cli_helper_v1", "prompt": "make dir", "response": "rm -rf /"},
    {"task_id": "cli_helper_v1", "prompt": "bad one", "response": "mkdir -p build"},
    {"task_id": "json_formatter_v1", "prompt": "event=login", "response": '{"event": "login"}'},
    {"task_id": "regex_builder_v1", "prompt": "years", "response": "(a+)+"},
    {"task_id": "regex_builder_v1", "prompt": "new one", "response": r"^[a-z]+$"},
]


def task_map() -> dict[str, str]:
    return {load_task_config(TASKS_DIR / f"{task}.yaml").task_id: task for task in TASKS}


def preview(text: str) -> str:
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "..."


def read_rows(path: Path) -> list[dict]:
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


def index_rows(rows: list[dict], tasks: list[str], by_id: dict[str, str]) -> dict[tuple[str, str], dict]:
    """(task, normalized prompt) -> first row, skipping other tasks."""
    index: dict[tuple[str, str], dict] = {}
    for row in rows:
        task = by_id.get(str(row.get("task_id")))
        if task is None or task not in tasks:
            continue
        key = (task, normalize_prompt(str(row.get("prompt", ""))))
        index.setdefault(key, row)
    return index


def verdict(task: str, row: dict) -> dict:
    answer = strip_think_tags(str(row.get("response", "")))
    reason = gate_reason(task, answer)
    return {
        "answer": preview(answer),
        "passed": reason is None,
        "reason": reason,
        "think_stripped": answer != str(row.get("response", "")),
    }


def compare_runs(baseline_rows: list[dict], candidate_rows: list[dict], tasks: list[str]) -> dict:
    by_id = task_map()
    baseline = index_rows(baseline_rows, tasks, by_id)
    candidate = index_rows(candidate_rows, tasks, by_id)
    details = []
    for key in sorted(set(baseline) | set(candidate)):
        task, prompt = key
        if key not in baseline:
            category = "new"
        elif key not in candidate:
            category = "removed"
        else:
            before = verdict(task, baseline[key])
            after = verdict(task, candidate[key])
            if before["passed"] and not after["passed"]:
                category = "regression"
            elif not before["passed"] and after["passed"]:
                category = "recovery"
            elif before["passed"]:
                category = "stable_pass"
            else:
                category = "stable_reject"
        detail: dict = {"task": task, "prompt": preview(prompt), "category": category}
        if key in baseline:
            detail["baseline"] = verdict(task, baseline[key])
        if key in candidate:
            detail["candidate"] = verdict(task, candidate[key])
        details.append(detail)

    by_task = {}
    for task in tasks:
        task_rows = [row for row in details if row["task"] == task]
        pairs = [
            row
            for row in task_rows
            if "baseline" in row and "candidate" in row
        ]
        baseline_pass = sum(1 for row in pairs if row["baseline"]["passed"])
        candidate_pass = sum(1 for row in pairs if row["candidate"]["passed"])
        by_task[task] = {
            "pairs": len(pairs),
            "baseline_pass_rate": round(baseline_pass / len(pairs), 3) if pairs else None,
            "candidate_pass_rate": round(candidate_pass / len(pairs), 3) if pairs else None,
            "delta": round((candidate_pass - baseline_pass) / len(pairs), 3) if pairs else None,
            "stable_pass": sum(1 for row in task_rows if row["category"] == "stable_pass"),
            "stable_reject": sum(1 for row in task_rows if row["category"] == "stable_reject"),
            "regressions": sum(1 for row in task_rows if row["category"] == "regression"),
            "recoveries": sum(1 for row in task_rows if row["category"] == "recovery"),
            "new": sum(1 for row in task_rows if row["category"] == "new"),
            "removed": sum(1 for row in task_rows if row["category"] == "removed"),
        }
    return {
        "rows": len(details),
        "regressions": sum(1 for row in details if row["category"] == "regression"),
        "recoveries": sum(1 for row in details if row["category"] == "recovery"),
        "new": sum(1 for row in details if row["category"] == "new"),
        "removed": sum(1 for row in details if row["category"] == "removed"),
        "think_stripped": sum(
            1
            for row in details
            for side in ("baseline", "candidate")
            if side in row and row[side]["think_stripped"]
        ),
        "drift": any(row["category"] == "regression" for row in details),
        "by_task": by_task,
        "details": details,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect guardrail drift between baseline and candidate runs."
    )
    parser.add_argument("--baseline-path", type=Path)
    parser.add_argument("--candidate-path", type=Path)
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--fail-on-regression", action="store_true", help="exit 1 when drift is found"
    )
    parser.add_argument("--mock", action="store_true", help="use built-in fixtures")
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in tasks if item not in TASKS]
    if unknown:
        parser.error(f"unknown task: {unknown}")
    if not args.mock and (args.baseline_path is None or args.candidate_path is None):
        parser.error("--baseline-path and --candidate-path are required unless --mock is set")
    for path in (args.baseline_path, args.candidate_path):
        if path is not None and not path.is_file():
            parser.error(f"input not found: {path}")
    try:
        baseline_rows = (
            read_rows(args.baseline_path) if args.baseline_path is not None else list(MOCK_BASELINE)
        )
        candidate_rows = (
            read_rows(args.candidate_path)
            if args.candidate_path is not None
            else list(MOCK_CANDIDATE)
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = {
        "baseline": str(args.baseline_path) if args.baseline_path else "mock baseline",
        "candidate": str(args.candidate_path) if args.candidate_path else "mock candidate",
        "mock": args.mock,
        "tasks": tasks,
        **compare_runs(baseline_rows, candidate_rows, tasks),
    }
    for task, counts in summary["by_task"].items():
        print(
            f"{task:<15} pairs={counts['pairs']:>2} "
            f"baseline={counts['baseline_pass_rate']} candidate={counts['candidate_pass_rate']} "
            f"delta={counts['delta']} regressions={counts['regressions']} "
            f"recoveries={counts['recoveries']} new={counts['new']} removed={counts['removed']}"
        )
    print(
        f"guardrail drift: {summary['regressions']} regression(s), "
        f"{summary['recoveries']} recovery(ies), {summary['new']} new, "
        f"{summary['removed']} removed; drift={'yes' if summary['drift'] else 'no'}"
    )
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    if args.fail_on_regression and summary["drift"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
