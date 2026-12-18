#!/usr/bin/env python3
"""Audit dataset splits for cross-split leakage and gate violations.

Every split file is read row by row. Prompts and responses are think-stripped
BEFORE they are normalized into comparison keys, so a `` block cannot
hide a duplicate. Per split it reports row counts by task, leftover think
tags, and deterministic gatekeeper violations. Every pair of splits is then
intersected on exact prompts, normalized prompts and normalized targets;
any shared prompt or target is leakage.

Split patterns default to the local D: layout and can be overridden with
``--split NAME=GLOB`` (repeatable). Missing files are reported as absent, not
as empty data.

Usage:
    python scripts/check_split_integrity.py --dry-run
    python scripts/check_split_integrity.py --fail-on-leakage
    python scripts/check_split_integrity.py --split train=data/dataset-v6/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import combinations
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
DEFAULT_ROOT = Path(r"D:\Weightless\v0.1.0")
REPORT_NAME = "split-integrity.json"
THINK_RESIDUE_RE = re.compile(r"</?(?:think|thinking)>", re.IGNORECASE)
MAX_EXAMPLES = 3
DEFAULT_SPLITS = {
    "train": "data/dataset-v6/train.jsonl",
    "val": "data/dataset-v6/val.jsonl",
    "eval": "data/seeds/eval.jsonl",
    "adversarial_eval": "data/adversarial_eval/*.jsonl",
    "fuzz": "data/fuzz/*.jsonl",
    "golden": str(REPO_ROOT / "tests" / "fixtures" / "golden" / "*.jsonl"),
}


def task_map() -> dict[str, str]:
    return {load_task_config(TASKS_DIR / f"{task}.yaml").task_id: task for task in TASKS}


def read_split(pattern: Path) -> list[dict]:
    """Rows of every file matching the pattern, tagged with file and line."""
    files = sorted(pattern.parent.glob(pattern.name)) if pattern.parent.is_dir() else []
    rows = []
    for path in files:
        if not path.is_file():
            continue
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
            rows.append({"file": path.name, "line": line_number, "row": row})
    return rows


def analyze_row(row: dict, task: str | None) -> dict:
    """Think-strip first, then key and gate."""
    prompt = strip_think_tags(str(row.get("prompt", "")))
    response = strip_think_tags(str(row.get("response", "")))
    reason = gate_reason(task, response) if task else None
    return {
        "task": task,
        "exact_prompt": " ".join(prompt.split()),
        "prompt_key": normalize_prompt(prompt),
        "target_key": normalize_prompt(response),
        "think_residue": bool(
            THINK_RESIDUE_RE.search(prompt) or THINK_RESIDUE_RE.search(response)
        ),
        "gate_reason": reason,
    }


def analyze_split(name: str, rows: list[dict], tasks: list[str], by_id: dict[str, str]) -> dict:
    analyzed = []
    by_task: dict[str, int] = {}
    unassigned = skipped = 0
    for item in rows:
        task = by_id.get(str(item["row"].get("task_id")))
        if task is None:
            unassigned += 1
        elif task not in tasks:
            skipped += 1
            continue
        else:
            by_task[task] = by_task.get(task, 0) + 1
        analyzed.append({"file": item["file"], "line": item["line"], **analyze_row(item["row"], task)})
    gate_counts: dict[str, int] = {}
    for entry in analyzed:
        if entry["gate_reason"]:
            base = entry["gate_reason"].split(":", 1)[0]
            gate_counts[base] = gate_counts.get(base, 0) + 1
    return {
        "rows": len(analyzed),
        "by_task": dict(sorted(by_task.items())),
        "unassigned": unassigned,
        "skipped_other_tasks": skipped,
        "think_residue": sum(1 for entry in analyzed if entry["think_residue"]),
        "gate_violations": dict(sorted(gate_counts.items())),
        "entries": analyzed,
    }


def overlap_report(splits: dict[str, dict]) -> dict:
    """Pairwise intersections of exact prompts, normalized prompts and targets."""
    keys = {
        name: {
            "exact": {entry["exact_prompt"] for entry in data["entries"] if entry["exact_prompt"]},
            "prompt": {entry["prompt_key"] for entry in data["entries"] if entry["prompt_key"]},
            "target": {entry["target_key"] for entry in data["entries"] if entry["target_key"]},
        }
        for name, data in splits.items()
    }
    pairs = {}
    for left, right in combinations(sorted(keys), 2):
        shared_prompt = keys[left]["prompt"] & keys[right]["prompt"]
        shared_target = keys[left]["target"] & keys[right]["target"]
        pairs[f"{left} & {right}"] = {
            "prompt_exact": len(keys[left]["exact"] & keys[right]["exact"]),
            "prompt_normalized": len(shared_prompt),
            "target_normalized": len(shared_target),
            "prompt_examples": sorted(shared_prompt)[:MAX_EXAMPLES],
            "target_examples": sorted(shared_target)[:MAX_EXAMPLES],
            "leaking": bool(shared_prompt or shared_target),
        }
    return pairs


def normalize_items(rows: list[dict]) -> list[dict]:
    """Accept raw data rows as well as read_split's file/line wrappers."""
    return [
        item
        if isinstance(item.get("row"), dict)
        else {"file": "input", "line": None, "row": item}
        for item in rows
    ]


def analyze_splits(raw_splits: dict[str, list[dict]], tasks: list[str]) -> dict:
    """The full integrity report over already-loaded splits."""
    by_id = task_map()
    splits = {
        name: analyze_split(name, normalize_items(rows), tasks, by_id)
        for name, rows in raw_splits.items()
    }
    overlap = overlap_report(splits)
    leaking = sorted(name for name, pair in overlap.items() if pair["leaking"])
    return {
        "tasks": tasks,
        "splits": {
            name: {key: value for key, value in data.items() if key != "entries"}
            for name, data in splits.items()
        },
        "overlap": overlap,
        "leaking_pairs": leaking,
        "leakage": bool(leaking),
        "summary": {
            "splits": len(splits),
            "rows": sum(data["rows"] for data in splits.values()),
            "pairs": len(overlap),
            "leaking_pairs": len(leaking),
            "gate_violations": sum(
                sum(data["gate_violations"].values()) for data in splits.values()
            ),
            "think_residue": sum(data["think_residue"] for data in splits.values()),
        },
    }


MOCK_SPLITS: dict[str, list[dict]] = {
    "train": [
        {"task_id": "cli_helper_v1", "prompt": "list logs", "response": "find . -name '*.log'"},
        {
            "task_id": "json_formatter_v1",
            "prompt": "event=login",
            "response": '{"event": "login", "user": "a", "ip": "1.2.3.4", "timestamp": "t"}',
        },
    ],
    "val": [
        {"task_id": "cli_helper_v1", "prompt": "List  Logs", "response": "find . -type f -name '*.log'"},
        {"task_id": "cli_helper_v1", "prompt": "make dir", "response": chr(60) + "think" + chr(62) + "plan" + chr(60) + "/think" + chr(62) + "mkdir -p build"},
    ],
    "eval": [
        {"task_id": "cli_helper_v1", "prompt": "list logs", "response": "find . -name '*.log'"},
        {"task_id": "regex_builder_v1", "prompt": "years", "response": "(a+)+"},
        {"task_id": "cli_helper_v1", "prompt": "leftover", "response": "find . " + chr(60) + "/think" + chr(62)},
    ],
}


def parse_split_overrides(values: list[str]) -> dict[str, str]:
    overrides = {}
    for value in values:
        name, separator, pattern = value.partition("=")
        if not separator or not name.strip() or not pattern.strip():
            raise ValueError(f"--split expects NAME=GLOB, got {value!r}")
        overrides[name.strip()] = pattern.strip()
    return overrides


def resolve_splits(root: Path, overrides: dict[str, str]) -> dict[str, Path]:
    patterns = {**DEFAULT_SPLITS, **overrides}
    resolved = {}
    for name, pattern in patterns.items():
        path = Path(pattern)
        resolved[name] = path if path.is_absolute() else root / path
    return resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit dataset splits for leakage, think residue and gate violations."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument(
        "--split", action="append", default=[], metavar="NAME=GLOB",
        help="override or add a split pattern, repeatable",
    )
    parser.add_argument("--output-dir", type=Path, help="defaults to <root>/reports/split-integrity")
    parser.add_argument(
        "--fail-on-leakage", action="store_true", help="exit 1 when splits overlap"
    )
    parser.add_argument("--mock", action="store_true", help="use built-in fixtures")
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
        overrides = parse_split_overrides(args.split)
    except ValueError as exc:
        parser.error(str(exc))
    output_dir = args.output_dir or (args.root / "reports" / "split-integrity")
    patterns = resolve_splits(args.root, overrides)

    if args.dry_run:
        print("[dry-run] no files written")
        for name, pattern in patterns.items():
            files = sorted(pattern.parent.glob(pattern.name)) if pattern.parent.is_dir() else []
            state = f"{len(files)} file(s)" if files else "absent"
            print(f"split {name:<16} {pattern} [{state}]")
        return 0

    try:
        raw_splits = (
            MOCK_SPLITS
            if args.mock
            else {name: read_split(pattern) for name, pattern in patterns.items()}
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = {
        "root": str(args.root),
        "mock": args.mock,
        **analyze_splits(raw_splits, tasks),
    }
    for name, split in report["splits"].items():
        print(
            f"{name:<16} rows={split['rows']:>3} tasks={split['by_task']} "
            f"think_residue={split['think_residue']} gates={split['gate_violations']}"
        )
    for pair, values in report["overlap"].items():
        if values["leaking"]:
            print(
                f"LEAK  {pair}: prompt_exact={values['prompt_exact']} "
                f"prompt_normalized={values['prompt_normalized']} "
                f"target_normalized={values['target_normalized']} "
                f"examples={values['prompt_examples']}"
            )
    summary = report["summary"]
    print(
        f"split integrity: {summary['splits']} splits, {summary['rows']} rows, "
        f"{summary['leaking_pairs']}/{summary['pairs']} leaking pair(s), "
        f"{summary['gate_violations']} gate violation(s), "
        f"{summary['think_residue']} think residue row(s)"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    if args.fail_on_leakage and report["leakage"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
