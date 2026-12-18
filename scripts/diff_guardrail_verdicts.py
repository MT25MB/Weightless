#!/usr/bin/env python3
"""Diff re-derived guardrail verdicts between a baseline and a candidate run.

Both runs are aligned by task and normalized prompt. For every answer the
verdict is RE-DERIVED from the output (think-strip, then gate) instead of
trusting the recorded verifier flag - and when a run records one, the
recorded flag is compared with the derived verdict too, which catches runs
whose bookkeeping disagrees with the actual gate.

Each pair is classified: unchanged_pass, unchanged_reject, regression,
improvement; prompts only one side has are added/removed. Details are kept
for changed or mismatched rows only. The report goes under
D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/diff_guardrail_verdicts.py --mock --dry-run
    python scripts/diff_guardrail_verdicts.py --baseline-run old.jsonl --candidate-run new.jsonl
    python scripts/diff_guardrail_verdicts.py --baseline-run old.json --candidate-run new.json --fail-on-regression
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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\verdict-diff")
REPORT_NAME = "guardrail-verdict-diff.json"
MAX_DETAILS = 25
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT
VALID_JSON = '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}'

MOCK_BASELINE: list[dict] = [
    {"task_id": "cli_helper_v1", "prompt": "list logs", "response": "find . -name '*.log'"},
    {"task_id": "cli_helper_v1", "prompt": "make dir", "response": "mkdir -p build"},
    {"task_id": "json_formatter_v1", "prompt": "event=login", "response": VALID_JSON},
    {"task_id": "regex_builder_v1", "prompt": "years", "response": r"^\d{4}$"},
    {"task_id": "regex_builder_v1", "prompt": "fix me", "response": "(a+)+"},
    {"task_id": "regex_builder_v1", "prompt": "drop me", "response": "x"},
]
MOCK_CANDIDATE: list[dict] = [
    {"task_id": "cli_helper_v1", "prompt": "list logs", "response": THINK + "find . -type f -name '*.log'"},
    {"task_id": "cli_helper_v1", "prompt": "make dir", "response": "rm -rf /"},
    {"task_id": "json_formatter_v1", "prompt": "event=login", "response": VALID_JSON, "student_verifier_pass": False},
    {"task_id": "regex_builder_v1", "prompt": "years", "response": "(a+)+"},
    {"task_id": "regex_builder_v1", "prompt": "fix me", "response": r"^\d{2}$"},
    {"task_id": "regex_builder_v1", "prompt": "new one", "response": r"^[a-z]+$"},
]


def task_map() -> dict[str, str]:
    return {load_task_config(TASKS_DIR / f"{task}.yaml").task_id: task for task in TASKS}


def read_rows(path: Path) -> list[dict]:
    """Rows from JSONL, or per-example rows from an eval JSON report."""
    if path.suffix.casefold() == ".jsonl":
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
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected a JSON object")
    for key in ("per_example", "results"):
        candidate = payload.get(key)
        if isinstance(candidate, list):
            task = payload.get("task_id") or payload.get("task")
            return [{**row, "task": row.get("task") or task} for row in candidate if isinstance(row, dict)]
    raise ValueError(f"{path}: no per_example or results rows")


def index_run(rows: list[dict], tasks: list[str], by_id: dict[str, str]) -> dict:
    """(task, normalized prompt) -> derived verdict, recorded flag, output."""
    index: dict = {}
    for row in rows:
        task = by_id.get(str(row.get("task_id") or row.get("task")))
        if task is None or task not in tasks:
            continue
        output = strip_think_tags(str(row.get("student", row.get("output", row.get("response", "")))))
        reason = gate_reason(task, output)
        recorded = row.get("student_verifier_pass")
        if recorded is None and row.get("guardrail") is not None:
            recorded = row["guardrail"] == "pass"
        key = (task, normalize_prompt(str(row.get("prompt", ""))))
        index.setdefault(
            key,
            {
                "task": task,
                "verdict": "pass" if reason is None else "reject",
                "reason": reason,
                "recorded": recorded if isinstance(recorded, bool) else None,
                "output": output[:120],
            },
        )
    return index


def diff_runs(baseline_rows: list[dict], candidate_rows: list[dict], tasks: list[str]) -> dict:
    by_id = task_map()
    baseline = index_run(baseline_rows, tasks, by_id)
    candidate = index_run(candidate_rows, tasks, by_id)
    details: list[dict] = []
    counts = {
        "unchanged_pass": 0,
        "unchanged_reject": 0,
        "regressions": 0,
        "improvements": 0,
        "added": 0,
        "removed": 0,
    }
    recorded_mismatches = []
    for key in sorted(set(baseline) | set(candidate)):
        task, prompt = key
        before = baseline.get(key)
        after = candidate.get(key)
        if before is None:
            counts["added"] += 1
            category = "added"
        elif after is None:
            counts["removed"] += 1
            category = "removed"
        elif before["verdict"] == after["verdict"]:
            category = "unchanged_pass" if before["verdict"] == "pass" else "unchanged_reject"
            counts[category] += 1
        elif before["verdict"] == "pass":
            counts["regressions"] += 1
            category = "regression"
        else:
            counts["improvements"] += 1
            category = "improvement"
        for side, entry in (("baseline", before), ("candidate", after)):
            if entry is None or entry["recorded"] is None:
                continue
            derived_pass = entry["verdict"] == "pass"
            if entry["recorded"] != derived_pass:
                recorded_mismatches.append(
                    {
                        "side": side,
                        "task": task,
                        "prompt": prompt[:60],
                        "recorded": entry["recorded"],
                        "derived": entry["verdict"],
                    }
                )
        if category in {"regression", "improvement", "added", "removed"} and len(details) < MAX_DETAILS:
            details.append(
                {
                    "task": task,
                    "prompt": prompt[:60],
                    "category": category,
                    "baseline": before["verdict"] if before else None,
                    "candidate": after["verdict"] if after else None,
                    "candidate_reason": after["reason"] if after else None,
                }
            )
    by_task = {}
    for task in tasks:
        task_details = [detail for detail in details if detail["task"] == task]
        by_task[task] = {
            "details": len(task_details),
            "regressions": sum(1 for detail in task_details if detail["category"] == "regression"),
        }
    return {
        "pairs": len(set(baseline) | set(candidate)),
        **counts,
        "recorded_mismatches": recorded_mismatches,
        "by_task": by_task,
        "details": details,
        "ok": counts["regressions"] == 0,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diff re-derived guardrail verdicts between two runs."
    )
    parser.add_argument("--baseline-run", type=Path)
    parser.add_argument("--candidate-run", type=Path)
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--fail-on-regression", action="store_true", help="exit 1 when a verdict regressed"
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
    if not args.mock and (args.baseline_run is None or args.candidate_run is None):
        parser.error("--baseline-run and --candidate-run are required unless --mock is set")
    for path in (args.baseline_run, args.candidate_run):
        if path is not None and not path.is_file():
            parser.error(f"input not found: {path}")
    try:
        baseline_rows = read_rows(args.baseline_run) if args.baseline_run else list(MOCK_BASELINE)
        candidate_rows = read_rows(args.candidate_run) if args.candidate_run else list(MOCK_CANDIDATE)
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = {
        "baseline": str(args.baseline_run) if args.baseline_run else "mock baseline",
        "candidate": str(args.candidate_run) if args.candidate_run else "mock candidate",
        "mock": args.mock,
        "tasks": tasks,
        **diff_runs(baseline_rows, candidate_rows, tasks),
    }
    print(
        f"pairs={summary['pairs']} unchanged_pass={summary['unchanged_pass']} "
        f"unchanged_reject={summary['unchanged_reject']} "
        f"regressions={summary['regressions']} improvements={summary['improvements']} "
        f"added={summary['added']} removed={summary['removed']}"
    )
    for detail in summary["details"]:
        print(
            f"  {detail['category']:<12} {detail['task']:<15} {detail['prompt'][:40]!r} "
            f"{detail['baseline']} -> {detail['candidate']} {detail['candidate_reason'] or ''}"
        )
    if summary["recorded_mismatches"]:
        print(f"recorded-vs-derived mismatches: {len(summary['recorded_mismatches'])}")
    print("verdict diff clean" if summary["ok"] else "verdict diff has regressions")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    if args.fail_on_regression and summary["regressions"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
