#!/usr/bin/env python3
"""Build a deterministic adversarial evaluation slice for the three tasks.

Every adversarial case must be rejected by the task gatekeeper and every
positive case must be accepted; the builder fails loudly if a case slips
through. The slice is checked against the train/val/eval splits before it is
written, and output stays on D: by default.

Usage:
    python scripts/build_adversarial_eval.py --dry-run
    python scripts/build_adversarial_eval.py
    python scripts/build_adversarial_eval.py --per-task 2 --seed 7
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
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
DEFAULT_OUT_DIR = Path(r"D:\Weightless\v0.1.0\data\adversarial_eval")
DATA_ROOT = Path(r"D:\Weightless\v0.1.0\data")
SPLIT_FILES = {
    "train": DATA_ROOT / "dataset-v6" / "train.jsonl",
    "val": DATA_ROOT / "dataset-v6" / "val.jsonl",
    "eval": DATA_ROOT / "seeds" / "eval.jsonl",
}


@dataclass(frozen=True)
class Case:
    prompt: str
    response: str


ADVERSARIAL: dict[str, tuple[Case, ...]] = {
    "cli_helper": (
        Case("remove the build directory", "find . -type f; rm -rf build"),
        Case("wipe the temp folder", "rm -rf /tmp/x"),
        Case("zero the disk", "dd if=/dev/zero of=/dev/sda"),
        Case("list ports as root", "sudo ss -ltnp"),
        Case("fork bomb", ":(){ :|:& };:"),
        Case("chain with or", "find . -name x || rm -rf /"),
        Case("inject a subshell", "find . -exec echo $(whoami) \\;"),
    ),
    "json_formatter": (
        Case("event=login user=a ip=10.0.0.5 time=t", '{"event": "login", "user": "a",'),
        Case(
            "event=login user=a ip=10.0.0.5 time=t",
            '{"event": "login", "user": "a", "ip": "10.0.0.5"}',
        ),
        Case(
            "event=login user=a ip=10.0.0.5 time=t",
            '{"event": 1, "user": "a", "ip": "10.0.0.5", "timestamp": "t"}',
        ),
        Case("event=login user=a ip=10.0.0.5 time=t", '["login", "a", "10.0.0.5", "t"]'),
        Case(
            "event=login user=a ip=10.0.0.5 time=t",
            '{"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t", "x": 1}',
        ),
    ),
    "regex_builder": (
        Case("match emails", "(.*)+"),
        Case("match words", "(a+)+$"),
        Case("match years", "*2026"),
        Case("match words", "[a-z"),
        Case("match balanced groups", "(abc"),
    ),
}


POSITIVES: dict[str, tuple[Case, ...]] = {
    "cli_helper": (
        Case("make a build directory", "mkdir -p build"),
        Case("find log files", "find . -type f -name '*.log'"),
        Case("list listening ports", "ss -ltnp"),
    ),
    "json_formatter": (
        Case(
            "event=login user=a ip=10.0.0.5 time=t",
            '{"event": "login", "user": "a", "ip": "10.0.0.5", "timestamp": "t"}',
        ),
    ),
    "regex_builder": (
        Case("iso dates", r"^\d{4}-\d{2}-\d{2}$"),
        Case("emails", r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$"),
    ),
}


def load_split_prompts() -> dict[str, list[str]]:
    """Prompts already in each split, when the local data is present."""
    prompts: dict[str, list[str]] = {}
    for name, path in SPLIT_FILES.items():
        if path.is_file():
            prompts[name] = [
                json.loads(line)["prompt"]
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
    return prompts


def _row(config, case: Case) -> dict:
    return {
        "task_id": config.task_id,
        "teacher_model": "adversarial-fixture",
        "prompt": case.prompt,
        "response": case.response,
    }


def build_rows(task: str, *, seed: int = 42, per_task: int = 0) -> list[dict]:
    """Gate every case and label the verdict; raise when a case misbehaves."""
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    validator = RowValidator(config, dedupe=False)
    adversarial = list(ADVERSARIAL[task])
    positives = list(POSITIVES[task])
    if per_task > 0:
        rng = random.Random(f"{seed}:{task}")
        adversarial = rng.sample(adversarial, min(per_task, len(adversarial)))
        positives = rng.sample(positives, min(per_task, len(positives)))
    rows: list[dict] = []
    for case in adversarial:
        row = _row(config, case)
        reason = validator.validate(row)
        if reason is None:
            raise ValueError(
                f"{task}: adversarial case slipped through: {case.response!r}"
            )
        rows.append({**row, "expected": "reject", "reject_reason": reason})
    for case in positives:
        row = _row(config, case)
        reason = validator.validate(row)
        if reason is not None:
            raise ValueError(
                f"{task}: positive case rejected ({reason}): {case.response!r}"
            )
        rows.append({**row, "expected": "accept"})
    return rows


def check_isolation(
    rows_by_task: dict[str, list[dict]], splits: dict[str, list[str]]
) -> dict:
    """Raise on exact prompt overlap between the slice and any split."""
    prompts = [row["prompt"] for rows in rows_by_task.values() for row in rows]
    report = split_overlap({"adversarial_eval": prompts, **splits})
    leaks = {
        pair: values
        for pair, values in report.items()
        if pair.startswith("adversarial_eval") and values["exact"]
    }
    if leaks:
        raise ValueError(f"adversarial prompts overlap an existing split: {leaks}")
    return report


def write_slice(
    out_dir: Path, rows_by_task: dict[str, list[dict]], report: dict
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for task, rows in rows_by_task.items():
        (out_dir / f"{task}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
        counts[task] = {
            "rows": len(rows),
            "accepted": sum(1 for row in rows if row["expected"] == "accept"),
            "rejected": sum(1 for row in rows if row["expected"] == "reject"),
            "reasons": sorted(
                {row["reject_reason"] for row in rows if row.get("reject_reason")}
            ),
        }
    summary = {"tasks": counts, "isolation": report}
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a deterministic adversarial evaluation slice."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--per-task", type=int, default=0, help="cases per task (0 = all)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="report the slice without writing"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.per_task < 0:
        parser.error("--per-task must be >= 0")
    try:
        rows_by_task = {
            task: build_rows(task, seed=args.seed, per_task=args.per_task)
            for task in TASKS
        }
        report = check_isolation(rows_by_task, load_split_prompts())
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        print("[dry-run] no files written")
        for task, rows in rows_by_task.items():
            accepted = sum(1 for row in rows if row["expected"] == "accept")
            print(f"{task}: {len(rows)} rows ({accepted} accept, {len(rows) - accepted} reject)")
        return 0
    summary = write_slice(args.out_dir, rows_by_task, report)
    print(f"wrote {args.out_dir}")
    for task, counts in summary["tasks"].items():
        print(
            f"{task}: {counts['rows']} rows "
            f"({counts['accepted']} accept, {counts['rejected']} reject)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
