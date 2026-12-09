#!/usr/bin/env python3
"""Build deterministic golden fixtures for the three tasks.

Each fixture is a boundary case (nested mkdir, nested JSON input, anchored
character classes, ...). Every fixture must pass the task gatekeeper, and no
prompt may overlap the train/val/eval splits. Output defaults to D:.

Usage:
    python scripts/build_golden_fixtures.py --dry-run
    python scripts/build_golden_fixtures.py
    python scripts/build_golden_fixtures.py --seed 7 --output-dir D:/Weightless/v0.1.0/data/golden-fixtures
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.filter_data import RowValidator, split_overlap
from weightless.task_schema import load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\data\golden-fixtures")
DATA_ROOT = Path(r"D:\Weightless\v0.1.0\data")
SPLIT_FILES = {
    "train": DATA_ROOT / "dataset-v6" / "train.jsonl",
    "val": DATA_ROOT / "dataset-v6" / "val.jsonl",
    "eval": DATA_ROOT / "seeds" / "eval.jsonl",
}

FIXTURES: dict[str, tuple[dict, ...]] = {
    "cli_helper": (
        {
            "prompt": "Create a nested build directory",
            "response": "mkdir -p /tmp/build/nested",
        },
        {
            "prompt": "Create one directory without parents",
            "response": "mkdir /tmp/single",
        },
        {
            "prompt": "Find log files and sort them",
            "response": "find . -type f -name '*.log' | sort",
        },
        {
            "prompt": "Count ERROR lines in the app log",
            "response": 'grep -c "ERROR" app.log',
        },
    ),
    "json_formatter": (
        {
            "prompt": 'event=signup user=zoe ip=10.0.0.9 time=2026-12-06T09:00:00Z',
            "response": (
                '{"event": "signup", "user": "zoe", "ip": "10.0.0.9", '
                '"timestamp": "2026-12-06T09:00:00Z"}'
            ),
        },
        {
            "prompt": '{"meta": {"user": "bob", "ip": "192.168.1.20"}, "event": "logout"}',
            "response": (
                '{"event": "logout", "user": "bob", "ip": "192.168.1.20", '
                '"timestamp": ""}'
            ),
        },
        {
            "prompt": 'event=upload user="carol \\"ops\\"" ip=10.0.0.8 time=t',
            "response": (
                '{"event": "upload", "user": "carol \\"ops\\"", "ip": "10.0.0.8", '
                '"timestamp": "t"}'
            ),
        },
        {
            "prompt": 'event=denied user=用户 ip=::1 time=2026-12-04T03:14:15Z',
            "response": (
                '{"event": "denied", "user": "用户", "ip": "::1", '
                '"timestamp": "2026-12-04T03:14:15Z"}'
            ),
        },
    ),
    "regex_builder": (
        {
            "prompt": "Matches ISO dates like 2026-12-05, anchored",
            "response": r"^\d{4}-\d{2}-\d{2}$",
        },
        {
            "prompt": "Matches Python identifiers: a letter or underscore, then word characters",
            "response": r"^[A-Za-z_][A-Za-z0-9_]*$",
        },
        {
            "prompt": "Matches emails like alice@example.com but not plain words",
            "response": r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$",
        },
        {
            "prompt": "Matches hex colours like #a8451f",
            "response": r"^#[0-9a-fA-F]{6}$",
        },
    ),
}


def _row(config, case: dict) -> dict:
    return {
        "task_id": config.task_id,
        "teacher_model": "golden-fixture",
        "prompt": case["prompt"],
        "response": case["response"],
    }


def build_fixtures(task: str, *, seed: int = 42) -> list[dict]:
    """Validate every fixture with its gatekeeper; raise on a bad one."""
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    validator = RowValidator(config, dedupe=False)
    cases = list(FIXTURES[task])
    random.Random(f"{seed}:{task}").shuffle(cases)
    rows: list[dict] = []
    for case in cases:
        row = _row(config, case)
        reason = validator.validate(row)
        if reason is not None:
            raise ValueError(f"{task}: fixture rejected ({reason}): {case['response']!r}")
        rows.append(row)
    return rows


def load_split_prompts() -> dict[str, list[str]]:
    prompts: dict[str, list[str]] = {}
    for name, path in SPLIT_FILES.items():
        if path.is_file():
            prompts[name] = [
                json.loads(line)["prompt"]
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
    return prompts


def check_isolation(
    rows_by_task: dict[str, list[dict]], splits: dict[str, list[str]]
) -> dict:
    """Raise on exact prompt overlap between the fixtures and any split."""
    prompts = [row["prompt"] for rows in rows_by_task.values() for row in rows]
    report = split_overlap({"golden_fixtures": prompts, **splits})
    leaks = {
        pair: values
        for pair, values in report.items()
        if pair.startswith("golden_fixtures") and values["exact"]
    }
    if leaks:
        raise ValueError(f"golden fixture prompts overlap an existing split: {leaks}")
    return report


def write_fixtures(
    output_dir: Path, rows_by_task: dict[str, list[dict]], report: dict
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task, rows in rows_by_task.items():
        (output_dir / f"{task}.jsonl").write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
            encoding="utf-8",
        )
        summary[task] = {"rows": len(rows)}
    summary["isolation"] = report
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build deterministic golden fixtures for the three tasks."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        rows_by_task = {task: build_fixtures(task, seed=args.seed) for task in TASKS}
        report = check_isolation(rows_by_task, load_split_prompts())
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        print("[dry-run] no files written")
        for task, rows in rows_by_task.items():
            print(f"{task}: {len(rows)} fixtures")
        return 0
    summary = write_fixtures(args.output_dir, rows_by_task, report)
    print(f"wrote {args.output_dir}")
    for task in TASKS:
        print(f"{task}: {summary[task]['rows']} fixtures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
