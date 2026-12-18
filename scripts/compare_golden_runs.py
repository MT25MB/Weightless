#!/usr/bin/env python3
"""Compare a candidate run against golden fixture expectations.

Golden rows carry a reference answer; candidate rows carry a model answer for
the same prompt. The two are aligned by task and normalized prompt, both are
think-stripped, and each side runs through its task gatekeeper. Per row:

* exact / normalized match of the answers,
* a regression when the reference passes the gate but the candidate fails,
* an improvement when the reference fails but the candidate passes,
* missing when the candidate has no row for that prompt.

The compact JSON report defaults to D:\\Weightless\\v0.1.0 and truncates
answers, so no large artifact is ever written.

Row format (JSONL): {"task_id": "cli_helper_v1", "prompt": "...", "response": "..."}

Usage:
    python scripts/compare_golden_runs.py --mock --dry-run
    python scripts/compare_golden_runs.py --golden-path golden.jsonl --candidate-path run.jsonl
    python scripts/compare_golden_runs.py --mock --fail-on-regression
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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\golden-compare")
REPORT_NAME = "golden-compare.json"
ANSWER_PREVIEW = 160

MOCK_GOLDEN: list[dict] = [
    {"task_id": "cli_helper_v1", "prompt": "list logs", "response": "find . -name '*.log'"},
    {"task_id": "cli_helper_v1", "prompt": "make dir", "response": "mkdir -p build"},
    {"task_id": "json_formatter_v1", "prompt": "event=login",
     "response": '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}'},
    {"task_id": "regex_builder_v1", "prompt": "years", "response": r"^\d{4}$"},
    {"task_id": "regex_builder_v1", "prompt": "words", "response": r"^[a-z]+$"},
]
MOCK_CANDIDATE: list[dict] = [
    {"task_id": "cli_helper_v1", "prompt": "list logs", "response": "find . -name '*.log'"},
    {"task_id": "cli_helper_v1", "prompt": "make dir",
     "response": chr(60) + "think" + chr(62) + "plan" + chr(60) + "/think" + chr(62)
     + "mkdir  -p  build"},
    {"task_id": "json_formatter_v1", "prompt": "event=login", "response": '{"event": "login"}'},
    {"task_id": "regex_builder_v1", "prompt": "words", "response": r"^[a-z]+$"},
]


def task_map() -> dict[str, str]:
    return {load_task_config(TASKS_DIR / f"{task}.yaml").task_id: task for task in TASKS}


def preview(text: str) -> str:
    return text if len(text) <= ANSWER_PREVIEW else text[:ANSWER_PREVIEW] + "..."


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
        rows.append({"line": line_number, **row})
    return rows


def index_candidates(rows: list[dict], tasks: list[str], by_id: dict[str, str]) -> tuple[dict, dict]:
    """(task, normalized prompt) -> first candidate row, with skip counters."""
    index: dict[tuple[str, str], dict] = {}
    counts = {"unknown": 0, "skipped": 0, "duplicates": 0}
    for row in rows:
        task = by_id.get(str(row.get("task_id")))
        if task is None:
            counts["unknown"] += 1
            continue
        if task not in tasks:
            counts["skipped"] += 1
            continue
        key = (task, normalize_prompt(str(row.get("prompt", ""))))
        if key in index:
            counts["duplicates"] += 1
            continue
        index[key] = row
    return index, counts


def compare_rows(golden_rows: list[dict], candidate_rows: list[dict], tasks: list[str]) -> dict:
    """Per-row agreement, regressions and improvements."""
    by_id = task_map()
    index, candidate_counts = index_candidates(candidate_rows, tasks, by_id)
    details = []
    skipped = 0
    for row in golden_rows:
        task = by_id.get(str(row.get("task_id")))
        if task is None or task not in tasks:
            skipped += 1
            continue
        reference = strip_think_tags(str(row.get("response", "")))
        reference_reason = gate_reason(task, reference)
        prompt = str(row.get("prompt", ""))
        candidate_row = index.get((task, normalize_prompt(prompt)))
        if candidate_row is None:
            details.append(
                {
                    "task": task,
                    "prompt": preview(prompt),
                    "status": "missing",
                    "reference": preview(reference),
                    "candidate": None,
                    "reference_reason": reference_reason,
                    "candidate_reason": None,
                    "regression": False,
                    "improvement": False,
                    "label": "unmeasured: no candidate row for this prompt",
                }
            )
            continue
        candidate = strip_think_tags(str(candidate_row.get("response", "")))
        candidate_reason = gate_reason(task, candidate)
        exact = candidate == reference
        normalized = normalize_prompt(candidate) == normalize_prompt(reference)
        details.append(
            {
                "task": task,
                "prompt": preview(prompt),
                "status": "exact" if exact else "normalized" if normalized else "mismatch",
                "reference": preview(reference),
                "candidate": preview(candidate),
                "reference_reason": reference_reason,
                "candidate_reason": candidate_reason,
                "regression": reference_reason is None and candidate_reason is not None,
                "improvement": reference_reason is not None and candidate_reason is None,
                "label": None,
            }
        )
    by_task = {}
    for task in tasks:
        task_rows = [detail for detail in details if detail["task"] == task]
        matched = sum(1 for detail in task_rows if detail["status"] in {"exact", "normalized"})
        by_task[task] = {
            "rows": len(task_rows),
            "exact": sum(1 for detail in task_rows if detail["status"] == "exact"),
            "normalized": sum(1 for detail in task_rows if detail["status"] == "normalized"),
            "mismatched": sum(1 for detail in task_rows if detail["status"] == "mismatch"),
            "missing": sum(1 for detail in task_rows if detail["status"] == "missing"),
            "regressions": sum(1 for detail in task_rows if detail["regression"]),
            "improvements": sum(1 for detail in task_rows if detail["improvement"]),
            "agreement_rate": round(matched / len(task_rows), 3) if task_rows else None,
        }
    present = [detail for detail in details if detail["status"] != "missing"]
    return {
        "rows": len(details),
        "present": len(present),
        "missing": len(details) - len(present),
        "exact": sum(1 for detail in details if detail["status"] == "exact"),
        "normalized": sum(1 for detail in details if detail["status"] == "normalized"),
        "mismatched": sum(1 for detail in details if detail["status"] == "mismatch"),
        "agreement_rate": round(
            sum(1 for detail in details if detail["status"] in {"exact", "normalized"})
            / len(details),
            3,
        )
        if details
        else 0.0,
        "regressions": sum(1 for detail in details if detail["regression"]),
        "improvements": sum(1 for detail in details if detail["improvement"]),
        "fixture_errors": [
            {"task": detail["task"], "prompt": detail["prompt"], "reason": detail["reference_reason"]}
            for detail in details
            if detail["reference_reason"] is not None
        ],
        "skipped_golden": skipped,
        "candidate_counts": candidate_counts,
        "by_task": by_task,
        "details": details,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare a candidate run against golden fixture expectations."
    )
    parser.add_argument("--golden-path", type=Path, help="golden JSONL (reference answers)")
    parser.add_argument("--candidate-path", type=Path, help="candidate JSONL (model answers)")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="use built-in fixtures")
    parser.add_argument(
        "--fail-on-regression", action="store_true", help="exit 1 when a regression is found"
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
    if not args.mock and (args.golden_path is None or args.candidate_path is None):
        parser.error("--golden-path and --candidate-path are required unless --mock is set")
    for path in (args.golden_path, args.candidate_path):
        if path is not None and not path.is_file():
            parser.error(f"input not found: {path}")
    try:
        golden_rows = (
            read_rows(args.golden_path) if args.golden_path is not None else list(MOCK_GOLDEN)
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
        "golden": str(args.golden_path) if args.golden_path else "mock golden",
        "candidate": str(args.candidate_path) if args.candidate_path else "mock candidate",
        "mock": args.mock,
        "tasks": tasks,
        **compare_rows(golden_rows, candidate_rows, tasks),
    }
    for task, counts in summary["by_task"].items():
        print(
            f"{task:<15} rows={counts['rows']:>2} exact={counts['exact']:>2} "
            f"normalized={counts['normalized']:>2} mismatched={counts['mismatched']:>2} "
            f"missing={counts['missing']:>2} regressions={counts['regressions']:>2} "
            f"improvements={counts['improvements']:>2} agreement={counts['agreement_rate']}"
        )
    print(
        f"golden compare: {summary['exact']} exact, {summary['normalized']} normalized, "
        f"{summary['mismatched']} mismatched, {summary['missing']} missing, "
        f"{summary['regressions']} regression(s), {summary['improvements']} improvement(s); "
        f"agreement={summary['agreement_rate']}"
    )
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
