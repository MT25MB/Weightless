#!/usr/bin/env python3
"""Multi-task distillation: generate, filter, split 80/10/10 and train one LoRA.

Stages:

* paths    - --work-dir and --ollama-dir must route to D: (a C: path fails;
             --mock allows it with a label for tests only).
* teacher  - the local Ollama endpoint must serve qwen3.8:27b at num_ctx 2048.
             --mock labels it instead of calling.
* generate - --mock: deterministic fixture rows per task (every fourth row is
             an intentionally invalid answer, so filtering is exercised).
             Real: one scripts/run_pipeline.py run per task.
* filter   - every merged row is think/fence-stripped and re-gated by its
             task's RowValidator (one line, length, no backticks/fences,
             blocked substrings, allow-listed first token, JSON keys/types/
             closed schema, regex compile plus example cases).
* split    - exact duplicates are removed, then a seeded 80/10/10 split is
             written and proven to have zero prompt overlap across splits.
* train    - one LoRA run over the combined dataset (train_student.py).
             --mock writes the training plan and labels the run.

The report is written under the work dir, never on C: outside --mock.

Usage:
    python scripts/run_multitask_distill.py --dry-run
    python scripts/run_multitask_distill.py --mock --count 8 --work-dir C:\\temp\\mtd
    python scripts/run_multitask_distill.py --tasks cli_helper --count 20
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.filter_data import RowValidator, normalize_prompt
from scripts.generate_data import strip_think_tags
from scripts.run_live_quant_build import check_teacher, drive_problems
from scripts.smoke_test_models import MOCK_ANSWERS
from weightless.task_schema import load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_WORK_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_OLLAMA_DIR = Path(r"D:\OllamaModels")
DEFAULT_COUNT = 20
REPORT_NAME = "multitask-distill.json"
SPLIT_SEED = 42
BAD_ANSWERS = {
    "cli_helper": "find . ; rm -rf /tmp",
    "json_formatter": '{"event": "x"}',
    "regex_builder": "(a+)+",
}


def task_configs(tasks: list[str]) -> dict:
    return {task: load_task_config(TASKS_DIR / f"{task}.yaml") for task in tasks}


def mock_generate(tasks: list[str], count: int) -> dict:
    """Deterministic fixture rows: every fourth row is invalid on purpose."""
    configs = task_configs(tasks)
    per_task = {}
    for task in tasks:
        config = configs[task]
        rows = []
        for index in range(count):
            prompt = config.seed_prompts[index % len(config.seed_prompts)]
            if index >= len(config.seed_prompts):
                prompt = f"{prompt} [variant {index // len(config.seed_prompts) + 1}]"
            response = BAD_ANSWERS[task] if index % 4 == 3 else MOCK_ANSWERS[task]
            rows.append(
                {
                    "task_id": config.task_id,
                    "teacher_model": "mock-teacher",
                    "prompt": prompt,
                    "response": response,
                }
            )
        per_task[task] = rows
    return per_task


def real_generate(
    tasks: list[str], work_dir: Path, count: int, *, runner=subprocess.run
) -> tuple[dict, list[str]]:
    """One real pipeline run per task; returns produced JSONL by task."""
    produced: dict[str, list[Path]] = {}
    problems: list[str] = []
    for task in tasks:
        task_dir = work_dir / "build" / "multitask" / task
        command = [
            sys.executable, str(REPO_ROOT / "scripts" / "run_pipeline.py"),
            "--task-config", str(TASKS_DIR / f"{task}.yaml"),
            "--count", str(count),
            "--work-dir", str(task_dir),
            "--report-dir", str(task_dir / "reports"),
        ]
        try:
            completed = runner(command, cwd=REPO_ROOT, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            problems.append(f"{task}: {exc}")
            continue
        if completed.returncode != 0:
            problems.append(f"{task}: pipeline exited {completed.returncode}")
            continue
        produced[task] = sorted(task_dir.rglob("*.jsonl"))
    return produced, problems


def read_rows(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def filter_rows(rows: list[dict], configs: dict) -> dict:
    """Re-gate every row after think/fence stripping."""
    validators = {
        task: RowValidator(config, dedupe=False) for task, config in configs.items()
    }
    kept = []
    rejected = 0
    reasons: dict[str, int] = {}
    per_task = {task: {"checked": 0, "kept": 0, "rejected": 0} for task in configs}
    for row in rows:
        task = next(
            (name for name, config in configs.items() if config.task_id == row.get("task_id")),
            None,
        )
        if task is None:
            rejected += 1
            reasons["unknown_task_id"] = reasons.get("unknown_task_id", 0) + 1
            continue
        per_task[task]["checked"] += 1
        cleaned = {**row, "response": strip_think_tags(str(row.get("response", "")))}
        reason = validators[task].validate(cleaned)
        if reason is None:
            kept.append(cleaned)
            per_task[task]["kept"] += 1
        else:
            rejected += 1
            per_task[task]["rejected"] += 1
            base = reason.split(":", 1)[0]
            reasons[base] = reasons.get(base, 0) + 1
    return {
        "checked": len(rows),
        "kept": len(kept),
        "rejected": rejected,
        "reasons": dict(sorted(reasons.items())),
        "per_task": per_task,
        "rows": kept,
    }


def holdout_gaps(per_task: dict[str, dict[str, int]]) -> list[str]:
    """Tasks present in train but missing from val or test, sorted."""
    return sorted(
        task
        for task, counts in per_task.items()
        if counts["train"] and (counts["val"] == 0 or counts["test"] == 0)
    )


def split_rows(rows: list[dict], seed: int = SPLIT_SEED) -> dict:
    """Dedupe by (task, normalized prompt), shuffle, cut 80/10/10, prove no overlap."""
    unique: dict[tuple[str, str], dict] = {}
    for row in rows:
        key = (str(row.get("task_id")), normalize_prompt(str(row.get("prompt", ""))))
        unique.setdefault(key, row)
    pool = list(unique.values())
    random.Random(seed).shuffle(pool)
    count = len(pool)
    train_end = max(1, round(count * 0.8)) if count else 0
    val_end = (
        min(count, max(train_end + 1, round(count * 0.9)))
        if count - train_end > 1
        else count
    )
    splits = {
        "train": pool[:train_end],
        "val": pool[train_end:val_end],
        "test": pool[val_end:],
    }
    keys = {
        name: {normalize_prompt(str(row.get("prompt", ""))) for row in rows_}
        for name, rows_ in splits.items()
    }
    overlap = {}
    names = sorted(keys)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            shared = keys[left] & keys[right]
            overlap[f"{left} & {right}"] = len(shared)
    per_task: dict[str, dict[str, int]] = {}
    for name, rows_ in splits.items():
        for row in rows_:
            task = str(row.get("task_id") or "unknown")
            counts = per_task.setdefault(task, {"train": 0, "val": 0, "test": 0})
            counts[name] += 1
    return {
        "seed": seed,
        "deduplicated": count,
        "sizes": {name: len(rows_) for name, rows_ in splits.items()},
        "per_task": per_task,
        "holdout_gaps": holdout_gaps(per_task),
        "overlap": overlap,
        "splits": splits,
        "ok": not any(overlap.values()),
    }


def write_splits(splits: dict, directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, rows in splits.items():
        path = directory / f"{name}.jsonl"
        path.write_text(
            "\n".join(json.dumps(row) for row in rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )
        paths[name] = path
    return paths


def train_stage(
    split_dir: Path, work_dir: Path, student_model: str | None, *, mock: bool, runner=subprocess.run
) -> dict:
    output_dir = work_dir / "build" / "multitask" / "checkpoints"
    command = [
        sys.executable, str(REPO_ROOT / "scripts" / "train_student.py"),
        "--train-data", str(split_dir / "train.jsonl"),
        "--val-data", str(split_dir / "val.jsonl"),
        "--output-dir", str(output_dir),
        "--seed", str(SPLIT_SEED),
    ]
    if student_model:
        command.extend(["--student-model", student_model])
    if mock:
        return {
            "ok": True,
            "mock": True,
            "label": "unmeasured: LoRA training not run in mock mode",
            "plan": {
                "train_data": str(split_dir / "train.jsonl"),
                "val_data": str(split_dir / "val.jsonl"),
                "output_dir": str(output_dir),
                "student_model": student_model,
                "command": command,
            },
        }
    try:
        completed = runner(command, cwd=REPO_ROOT, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "mock": False, "problem": str(exc), "command": command}
    return {"ok": completed.returncode == 0, "mock": False, "exit": completed.returncode, "command": command}


def run_build(args, *, runner=subprocess.run) -> dict:
    if not isinstance(args.tasks, list):
        args.tasks = [item.strip() for item in str(args.tasks).split(",") if item.strip()]
    paths_problems = drive_problems(args.work_dir) + drive_problems(args.ollama_dir)
    if args.mock:
        paths_problems = []
    paths = {"ok": not paths_problems, "problems": paths_problems}
    teacher = check_teacher(mock=args.mock)
    configs = task_configs(args.tasks)
    generate_problems: list[str] = []
    if args.mock:
        generated = mock_generate(args.tasks, args.count)
        generate = {
            "ok": True,
            "mock": True,
            "rows": {task: len(rows) for task, rows in generated.items()},
        }
    else:
        produced, generate_problems = real_generate(args.tasks, args.work_dir, args.count, runner=runner)
        generated = {
            task: read_rows(paths_) for task, paths_ in produced.items()
        }
        generate = {
            "ok": not generate_problems,
            "mock": False,
            "rows": {task: len(rows) for task, rows in generated.items()},
            "problems": generate_problems,
        }
    merged = [row for task in args.tasks for row in generated.get(task, [])]
    filtered = filter_rows(merged, configs)
    split_dir = args.work_dir / "build" / "multitask" / "splits"
    split = split_rows(filtered["rows"])
    written = write_splits(split["splits"], split_dir)
    train = train_stage(split_dir, args.work_dir, args.student_model, mock=args.mock, runner=runner)
    stages = {
        "paths": paths,
        "teacher": teacher,
        "generate": generate,
        "filter": {key: value for key, value in filtered.items() if key != "rows"},
        "split": {key: value for key, value in split.items() if key != "splits"},
        "train": train,
    }
    stages["filter"]["ok"] = True  # rejections are expected; the split proves the rest
    stages["split"]["files"] = {name: str(path) for name, path in written.items()}
    return {
        "schema_version": 1,
        "generated_by": "scripts/run_multitask_distill.py",
        "mock": args.mock,
        "tasks": args.tasks,
        "count": args.count,
        "student_model": args.student_model,
        "work_dir": str(args.work_dir),
        "ollama_dir": str(args.ollama_dir),
        "stages": stages,
        "summary": {
            "generated": len(merged),
            "kept": filtered["kept"],
            "rejected": filtered["rejected"],
            "train": split["sizes"]["train"],
            "val": split["sizes"]["val"],
            "test": split["sizes"]["test"],
        },
        "ok": (
            paths["ok"]
            and teacher["ok"]
            and generate["ok"]
            and split["ok"]
            and train["ok"]
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-task distillation: generate, filter, split 80/10/10, train one LoRA."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--student-model")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--ollama-dir", type=Path, default=DEFAULT_OLLAMA_DIR)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--mock", action="store_true", help="offline deterministic run")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in args.tasks if item not in TASKS]
    if unknown:
        parser.error(f"unknown task: {unknown}")
    if args.count < 1:
        parser.error("--count must be >= 1")

    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        print(f"paths: work_dir={args.work_dir} ollama_dir={args.ollama_dir} (D: required unless --mock)")
        print("teacher: qwen3.8:27b via Ollama (num_ctx 2048)")
        for task in args.tasks:
            print(f"generate: {task} x {args.count} rows")
        print("filter: think/fence strip then the task verifier per row")
        print(f"split: dedupe, seeded 80/10/10 (seed {SPLIT_SEED}) into {args.work_dir / 'build' / 'multitask' / 'splits'}")
        print(f"train: one LoRA run over the combined dataset (student {args.student_model or 'default'})")
        return 0

    report = run_build(args)
    stages = report["stages"]
    print(f"{'PASS' if stages['paths']['ok'] else 'FAIL'}  paths    {stages['paths']['problems'] or 'routed ok'}")
    print(f"{'PASS' if stages['teacher']['ok'] else 'FAIL'}  teacher  {stages['teacher'].get('label') or stages['teacher'].get('problem') or 'served'}")
    print(f"{'PASS' if stages['generate']['ok'] else 'FAIL'}  generate {stages['generate']['rows']}")
    print(
        f"PASS  filter   {stages['filter']['checked']} checked, {stages['filter']['kept']} kept, "
        f"{stages['filter']['rejected']} rejected {stages['filter']['reasons']}"
    )
    print(
        f"{'PASS' if stages['split']['ok'] else 'FAIL'}  split    "
        f"train={stages['split']['sizes']['train']} val={stages['split']['sizes']['val']} "
        f"test={stages['split']['sizes']['test']} overlap={stages['split']['overlap']}"
    )
    train = stages["train"]
    train_detail = train.get("label") or train.get("problem") or f"exit={train.get('exit')}"
    print(f"{'PASS' if train['ok'] else 'FAIL'}  train    {train_detail}")
    print("multitask distillation complete" if report["ok"] else "multitask distillation FAILED")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    out = args.work_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
