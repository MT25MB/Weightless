#!/usr/bin/env python3
"""Live distillation cycle: teacher -> generate -> filter -> split -> train -> export.

Stages:

* storage - --work-dir and --ollama-dir must route to D: (a C: path fails;
            --mock labels it as a test allowance for the offline suite).
* distill - scripts/run_multitask_distill.py: teacher check (qwen3.8:27b at
            num_ctx 2048), generation with checkpoint sidecars, think/fence
            stripping plus the deterministic task verifiers and dedupe, an
            80/10/10 train/val/test split, and one LoRA SFT run. --mock uses
            deterministic fixtures (every fourth row invalid, so rejection
            logging is exercised) and labels the teacher and training stages.
* export  - scripts/export_quant.py for q4_k_m and q8_0 through
            run_live_quant_build.export_stage. --mock writes planned metadata
            only (artifact_bytes: null, explicit unmeasured labels).

No paid API is called: generation talks to the loopback Ollama endpoint only
(enforced by the strict config models), and --mock calls nothing at all.
Heavy datasets, checkpoints and weights stay on D:.

Usage:
    python scripts/run_live_distill_cycle.py --dry-run
    python scripts/run_live_distill_cycle.py --mock --samples-per-task 8
    python scripts/run_live_distill_cycle.py --tasks cli_helper --samples-per-task 20
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import run_live_quant_build as rlb
from scripts import run_multitask_distill as rmd
from scripts.run_live_quant_build import drive_problems, export_stage

TASKS = rmd.TASKS
VARIANTS = rlb.VARIANTS
DEFAULT_WORK_DIR = rmd.DEFAULT_WORK_DIR
DEFAULT_OLLAMA_DIR = rmd.DEFAULT_OLLAMA_DIR
DEFAULT_SAMPLES_PER_TASK = rmd.DEFAULT_COUNT
REPORT_SUBDIR = Path("reports") / "live-distill-cycle"
REPORT_NAME = "live-distill-cycle.json"


def split_list(value, allowed: tuple[str, ...], label: str) -> list[str]:
    """Normalize a comma-separated value and reject unknown names."""
    if isinstance(value, list):
        return value
    names = [item.strip().casefold() for item in str(value).split(",") if item.strip()]
    if not names:
        raise ValueError(f"no {label} selected")
    unknown = [name for name in names if name not in allowed]
    if unknown:
        raise ValueError(f"unknown {label}: {unknown}; expected one of {list(allowed)}")
    return names


def storage_stage(args: argparse.Namespace) -> dict:
    """Work dir and Ollama dir must be on D:; --mock labels C: allowances."""
    problems = drive_problems(args.work_dir) + drive_problems(args.ollama_dir)
    labels: list[dict] = []
    if problems and args.mock:
        labels.append(
            {
                "row": "paths",
                "label": (
                    "mock: C: path allowed for tests "
                    f"({args.work_dir} / {args.ollama_dir})"
                ),
            }
        )
        problems = []
    return {
        "ok": not problems,
        "problems": problems,
        "labels": labels,
        "work_dir": str(args.work_dir),
        "ollama_dir": str(args.ollama_dir),
    }


def build(args: argparse.Namespace, runner=subprocess.run) -> dict:
    """Run the distillation stages, then the quantization export."""
    tasks = split_list(args.tasks, TASKS, "task")
    variants = split_list(args.variants, VARIANTS, "variant")
    if args.samples_per_task < 1:
        raise ValueError("--samples-per-task must be >= 1")
    distill_args = argparse.Namespace(
        tasks=tasks,
        student_model=args.student_model,
        work_dir=args.work_dir,
        ollama_dir=args.ollama_dir,
        count=args.samples_per_task,
        mock=args.mock,
        dry_run=False,
    )
    distill = rmd.run_build(distill_args, runner=runner)
    export = export_stage(variants, args.work_dir, mock=args.mock, runner=runner)
    storage = storage_stage(args)
    return {
        "schema_version": 1,
        "generated_by": "scripts/run_live_distill_cycle.py",
        "mock": bool(args.mock),
        "tasks": tasks,
        "variants": variants,
        "samples_per_task": args.samples_per_task,
        "work_dir": str(args.work_dir),
        "ollama_dir": str(args.ollama_dir),
        "storage": storage,
        "distill": distill,
        "export": export,
        "ok": storage["ok"] and distill["ok"] and export["ok"],
    }


def plan(args: argparse.Namespace) -> list[str]:
    """Resolved dry-run plan; validates the task, variant and sample inputs."""
    tasks = split_list(args.tasks, TASKS, "task")
    variants = split_list(args.variants, VARIANTS, "variant")
    if args.samples_per_task < 1:
        raise ValueError("--samples-per-task must be >= 1")
    build_dir = args.work_dir / "build" / "multitask"
    return [
        "[dry-run] no model calls, no files written",
        f"storage: work_dir={args.work_dir} ollama_dir={args.ollama_dir} (D: required unless --mock)",
        "teacher: local Ollama endpoint at num_ctx 2048 (checked on real runs)",
        f"generate: {len(tasks)} task(s) x {args.samples_per_task} row(s) -> {build_dir}",
        "filter: think/fence strip + deterministic task verifiers, then dedupe",
        "split: 80/10/10 -> train.jsonl / val.jsonl / test.jsonl",
        f"train: LoRA SFT -> {build_dir / 'checkpoints'}",
        f"export: {variants} -> {args.work_dir / 'artifacts' / 'live-build'}",
        f"report: {args.work_dir / REPORT_SUBDIR / REPORT_NAME}",
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a full local distillation cycle from teacher to quantized export.",
        epilog="Exit code: 1 when any stage fails, 2 on invalid input.",
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--ollama-dir", type=Path, default=DEFAULT_OLLAMA_DIR)
    parser.add_argument("--samples-per-task", type=int, default=DEFAULT_SAMPLES_PER_TASK)
    parser.add_argument("--student-model")
    parser.add_argument("--mock", action="store_true", help="offline deterministic run")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def run(
    argv: list[str] | None = None,
    runner=subprocess.run,
    *,
    report_name: str = REPORT_NAME,
) -> int:
    """The CLI body; sibling entry points reuse it with their own report name."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.dry_run:
            for line in plan(args):
                print(line)
            return 0
        report = build(args, runner)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for name in ("storage", "distill", "export"):
        entry = report[name]
        print(f"{'PASS' if entry.get('ok') else 'FAIL'}  {name}")
    for name, entry in report["distill"]["stages"].items():
        print(f"  {name:<9} {'ok' if entry.get('ok') else 'FAIL'}")
    out_dir = args.work_dir / REPORT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / report_name
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


def main(argv: list[str] | None = None, runner=subprocess.run) -> int:
    return run(argv, runner)


if __name__ == "__main__":
    raise SystemExit(main())
