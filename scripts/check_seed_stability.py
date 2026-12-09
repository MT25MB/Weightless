#!/usr/bin/env python3
"""Measure seed-to-seed variance of the gates and split isolation.

For every seed and task this builds the seeded fuzz batch (see
scripts/fuzz_prompts.py), then for each case:

* gates the plain answer;
* wraps it in a long think block, strips it again and gates the result.

That yields per-seed counts for pass rate, think-block changes, whether the
stripped answer stayed intact, and whether stripping flipped the verdict.
Each seed also splits its fuzzed prompt pool into train/val/eval and proves
the splits do not overlap.

The report is compact (counts only, never the prompts) and written as JSON
plus Markdown under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/check_seed_stability.py --dry-run
    python scripts/check_seed_stability.py --mock
    python scripts/check_seed_stability.py --seeds 1,2,3 --tasks cli_helper --count 4
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import fuzz_prompts as fz
from scripts.filter_data import normalize_prompt, split_overlap
from scripts.generate_data import strip_think_tags
from scripts.stress_context_budget import gate_reason

TASKS = fz.TASKS
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\seed-stability")
DEFAULT_SEEDS = (1, 2, 3, 4, 5)
MOCK_SEEDS = (1, 2, 3)
DEFAULT_COUNT = 8
MOCK_COUNT = 4
JSON_NAME = "seed-stability.json"
MD_NAME = "seed-stability.md"
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning kept long enough to matter" + LT + "/think" + GT


def spread(values: list[float]) -> dict:
    """Mean, spread and population stdev of one metric across seeds."""
    if not values:
        return {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0, "spread": 0.0, "stdev": 0.0}
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "spread": round(max(values) - min(values), 3),
        "stdev": round(statistics.pstdev(values), 3),
    }


def evaluate_case(task: str, response: str) -> dict:
    """Gate the answer plain, then again after wrapping and stripping think."""
    plain_reason = gate_reason(task, response)
    wrapped = THINK + response
    stripped = strip_think_tags(wrapped)
    wrapped_reason = gate_reason(task, stripped)
    return {
        "plain_passed": plain_reason is None,
        "plain_reason": plain_reason,
        "think_changed": stripped != wrapped,
        "stripped_intact": stripped == response,
        "verdict_flipped": plain_reason != wrapped_reason,
        "wrapped_reason": wrapped_reason,
    }


def seed_rows(seed: int, tasks: list[str], count: int) -> list[dict]:
    rows = []
    for task in tasks:
        cases = fz.build_cases(task, seed=seed, count=count)
        verdicts = [evaluate_case(task, case["response"]) for case in cases]
        passed = sum(1 for verdict in verdicts if verdict["plain_passed"])
        rows.append(
            {
                "seed": seed,
                "task": task,
                "cases": len(cases),
                "passed": passed,
                "pass_rate": round(passed / len(cases), 3) if cases else 0.0,
                "think_changed": sum(1 for verdict in verdicts if verdict["think_changed"]),
                "stripped_intact": sum(1 for verdict in verdicts if verdict["stripped_intact"]),
                "verdict_flipped": sum(1 for verdict in verdicts if verdict["verdict_flipped"]),
            }
        )
    return rows


def split_check(seed: int, tasks: list[str], count: int) -> dict:
    """Split the seed's fuzzed prompt pool and prove no prompt leaks across."""
    pool = sorted(
        {
            normalize_prompt(case["prompt"])
            for task in tasks
            for case in fz.build_cases(task, seed=seed, count=count)
            if normalize_prompt(case["prompt"])
        }
    )
    rng = random.Random(f"split:{seed}")
    rng.shuffle(pool)
    train_end = max(1, round(len(pool) * 0.6))
    val_end = max(train_end + 1, round(len(pool) * 0.8))
    splits = {
        "train": pool[:train_end],
        "val": pool[train_end:val_end],
        "eval": pool[val_end:],
    }
    overlap = split_overlap(splits)
    leaked = {
        pair: values
        for pair, values in overlap.items()
        if values["exact"]
    }
    return {
        "seed": seed,
        "sizes": {name: len(rows) for name, rows in splits.items()},
        "overlap": overlap,
        "leaked": leaked,
        "ok": not leaked,
    }


def aggregate(rows: list[dict], tasks: list[str]) -> dict:
    summary = {}
    for task in tasks:
        task_rows = [row for row in rows if row["task"] == task]
        summary[task] = {
            "pass_rate": spread([row["pass_rate"] for row in task_rows]),
            "think_changed": spread([float(row["think_changed"]) for row in task_rows]),
            "stripped_intact": spread([float(row["stripped_intact"]) for row in task_rows]),
            "verdict_flipped": spread([float(row["verdict_flipped"]) for row in task_rows]),
        }
    return summary


def run_analysis(seeds: list[int], tasks: list[str], count: int) -> dict:
    rows = [row for seed in seeds for row in seed_rows(seed, tasks, count)]
    splits = [split_check(seed, tasks, count) for seed in seeds]
    return {
        "schema_version": 1,
        "generated_by": "scripts/check_seed_stability.py",
        "seeds": seeds,
        "tasks": tasks,
        "count": count,
        "rows": rows,
        "per_task": aggregate(rows, tasks),
        "splits": splits,
        "ok": all(split["ok"] for split in splits),
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Seed stability",
        "",
        f"- Seeds: {', '.join(str(seed) for seed in report['seeds'])}",
        f"- Cases per task per seed: {report['count']}",
        f"- Split isolation: {'ok' if report['ok'] else 'LEAKED'}",
        "",
        "## Per-task spread across seeds",
        "",
        "| Task | Pass rate mean | Stdev | Spread | Think changed | Stripped intact | Verdict flipped |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for task, metrics in report["per_task"].items():
        rate = metrics["pass_rate"]
        lines.append(
            f"| {task} | {rate['mean']} | {rate['stdev']} | {rate['spread']} | "
            f"{metrics['think_changed']['mean']} | {metrics['stripped_intact']['mean']} | "
            f"{metrics['verdict_flipped']['mean']} |"
        )
    lines.extend(
        [
            "",
            "## Per seed",
            "",
            "| Seed | Task | Cases | Passed | Pass rate | Think changed | Stripped intact | Verdict flipped |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["rows"]:
        lines.append(
            f"| {row['seed']} | {row['task']} | {row['cases']} | {row['passed']} | "
            f"{row['pass_rate']} | {row['think_changed']} | {row['stripped_intact']} | "
            f"{row['verdict_flipped']} |"
        )
    lines.extend(["", "## Split non-overlap", "", "| Seed | Train | Val | Eval | Leaked |", "| ---: | ---: | ---: | ---: | --- |"])
    for split in report["splits"]:
        lines.append(
            f"| {split['seed']} | {split['sizes']['train']} | {split['sizes']['val']} | "
            f"{split['sizes']['eval']} | {'no' if split['ok'] else split['leaked']} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_reports(report: dict, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / JSON_NAME
    md_path = output_dir / MD_NAME
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


def parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(item) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError("--seeds must be comma-separated integers") from exc
    if not seeds:
        raise ValueError("--seeds needs at least one seed")
    return seeds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure seed-to-seed variance of gates and split isolation."
    )
    parser.add_argument("--seeds", help="comma-separated seeds (default: 1,2,3,4,5)")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--count", type=int, help="cases per task per seed")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="small offline fixture run")
    parser.add_argument("--dry-run", action="store_true", help="plan only, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in tasks if item not in TASKS]
    if unknown:
        parser.error(f"unknown task: {unknown}")
    try:
        if args.seeds is not None:
            seeds = parse_seeds(args.seeds)
        else:
            seeds = list(MOCK_SEEDS if args.mock else DEFAULT_SEEDS)
    except ValueError as exc:
        parser.error(str(exc))
    count = args.count if args.count is not None else (MOCK_COUNT if args.mock else DEFAULT_COUNT)
    if count < 0:
        parser.error("--count must be >= 0")

    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        print(f"seeds: {seeds} | tasks: {tasks} | cases per task per seed: {count}")
        print(f"report would go to: {args.output_dir}")
        return 0

    report = run_analysis(seeds, tasks, count)
    report["mock"] = args.mock
    for task, metrics in report["per_task"].items():
        rate = metrics["pass_rate"]
        print(
            f"{task:<15} pass rate mean={rate['mean']} stdev={rate['stdev']} "
            f"spread={rate['spread']} | think changed mean={metrics['think_changed']['mean']} "
            f"| flipped mean={metrics['verdict_flipped']['mean']}"
        )
    leaked = [split["seed"] for split in report["splits"] if not split["ok"]]
    print(
        f"seed stability: {len(seeds)} seeds x {len(tasks)} tasks, "
        f"split leaks: {leaked or 'none'}"
    )
    paths = write_reports(report, args.output_dir)
    print(f"reports: {paths['json']}, {paths['markdown']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
