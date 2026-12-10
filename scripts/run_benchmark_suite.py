#!/usr/bin/env python3
"""Run the benchmark suite: eval, tier benchmarks and quant profiling.

Builds one command plan for the whole suite:

* eval    - per task: eval_model.py --golden ... --fail-on-regression, then
            eval_model.py --test-data ... --compare --parity with both
            variant candidates.
* bench   - one bench_targets.py command per hardware tier.
* profile - one profile_quants.py command per variant.

The verifiers (golden rows through the full task gate after think/fence
stripping) always run. --mock labels every planned command instead of
spawning it, and the tier x variant matrix keeps unmeasured cells explicitly
pending. --dry-run prints the whole plan and writes nothing.

The report goes under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/run_benchmark_suite.py --dry-run
    python scripts/run_benchmark_suite.py --mock
    python scripts/run_benchmark_suite.py --tasks cli_helper --variants q4_k_m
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

from scripts import sync_quant_site_results as sqsr
from scripts.check_push_readiness import check_git
from scripts.gate_golden_and_site import evaluate_golden
from scripts.run_live_quant_build import drive_problems
from scripts.run_tier_quant_benchmarks import execute
from scripts.smoke_test_models import QUANT_MODELS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
VARIANTS = ("q4_k_m", "q8_0")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_OLLAMA_DIR = Path(r"D:\OllamaModels")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\benchmark-suite")
REPORT_NAME = "benchmark-suite.json"
SERVED_MODELS = {"q4_k_m": QUANT_MODELS["Q4_K_M"], "q8_0": QUANT_MODELS["Q8_0"]}


def build_plan(
    tasks: list[str], variants: list[str], benchmarks_dir: Path, tiers: list[str]
) -> dict:
    """Every command the suite would run, grouped by family."""
    python = sys.executable
    eval_commands = []
    for task in tasks:
        config = str(TASKS_DIR / f"{task}.yaml")
        golden = str(GOLDEN_DIR / f"{task}.jsonl")
        eval_commands.append(
            [
                python, str(REPO_ROOT / "scripts" / "eval_model.py"),
                "--task-config", config,
                "--golden", golden,
                "--fail-on-regression",
                "--golden-out-json", str(benchmarks_dir / f"golden-{task}.json"),
                "--golden-out-md", str(benchmarks_dir / f"golden-{task}.md"),
            ]
        )
        parity = [
            python, str(REPO_ROOT / "scripts" / "eval_model.py"),
            "--task-config", config,
            "--test-data", golden,
            "--compare", "--parity",
        ]
        for variant in variants:
            parity += ["--candidate", f"{variant}={SERVED_MODELS[variant]}"]
        parity += [
            "--out-json", str(benchmarks_dir / f"parity-{task}.json"),
            "--out-md", str(benchmarks_dir / f"parity-{task}.md"),
        ]
        eval_commands.append(parity)
    bench = [
        [
            python, str(REPO_ROOT / "scripts" / "bench_targets.py"),
            "--test-data", str(GOLDEN_DIR / "cli_helper.jsonl"),
            "--target-group", tier,
            "--report-dir", str(benchmarks_dir),
        ]
        for tier in tiers
    ]
    profile = [
        [
            python, str(REPO_ROOT / "scripts" / "profile_quants.py"),
            "--quant", variant,
            "--tasks", ",".join(tasks),
            "--report-dir", str(benchmarks_dir),
        ]
        for variant in variants
    ]
    return {
        "eval": eval_commands,
        "bench": bench,
        "profile": profile,
        "total": len(eval_commands) + len(bench) + len(profile),
    }


def verifier_stage(tasks: list[str]) -> dict:
    result = evaluate_golden(tasks, GOLDEN_DIR, {})
    return {
        "ok": result["ok"],
        "rows": sum(entry.get("rows", 0) for entry in result["per_task"].values()),
        "regressions": result["regression_count"],
        "fixture_errors": len(result["fixture_errors"]),
    }


def build(args: argparse.Namespace, runner=None) -> dict:
    runner = runner or subprocess.run
    plan = build_plan(args.tasks, args.variants, args.benchmarks_dir, args.tiers)
    path_problems = drive_problems(args.model_dir) + drive_problems(args.ollama_dir)
    matrix = sqsr.results_matrix(args.benchmarks_dir, args.tiers, args.variants, mock=args.mock)
    stages = {
        "paths": {
            "ok": not path_problems or args.mock,
            "problems": path_problems,
            "label": "mock: C: paths allowed for tests" if args.mock and path_problems else None,
        },
        "verifiers": verifier_stage(args.tasks),
        "eval": execute("eval", plan["eval"], mock=args.mock, runner=runner),
        "bench": execute("bench", plan["bench"], mock=args.mock, runner=runner),
        "profile": execute("profile", plan["profile"], mock=args.mock, runner=runner),
        "matrix": matrix,
        "git": {"ok": True, "skipped": "mock", "files": []} if args.mock else check_git(REPO_ROOT),
    }
    return {
        "schema_version": 1,
        "generated_by": "scripts/run_benchmark_suite.py",
        "mock": args.mock,
        "tasks": args.tasks,
        "variants": args.variants,
        "tiers": args.tiers,
        "plan": plan,
        "stages": stages,
        "summary": {
            "planned_commands": plan["total"],
            "eval_commands": len(plan["eval"]),
            "bench_commands": len(plan["bench"]),
            "profile_commands": len(plan["profile"]),
            "matrix_cells": len(matrix["cells"]),
            "matrix_pending": matrix["pending"],
        },
        "ok": all(entry.get("ok") for entry in stages.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the benchmark suite: eval, tier benchmarks and quant profiling."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--variants", default="q4_k_m,q8_0")
    parser.add_argument("--tiers", default=",".join(sqsr.TIERS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ollama-dir", type=Path, default=DEFAULT_OLLAMA_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline deterministic run")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    args.variants = [item.strip().casefold() for item in args.variants.split(",") if item.strip()]
    args.tiers = [item.strip() for item in args.tiers.split(",") if item.strip()]
    unknown = (
        [item for item in args.tasks if item not in TASKS]
        + [item for item in args.variants if item not in VARIANTS]
        + [item for item in args.tiers if item not in sqsr.TIERS]
    )
    if unknown:
        parser.error(f"unknown task, variant or tier: {unknown}")

    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        plan = build_plan(args.tasks, args.variants, args.benchmarks_dir, args.tiers)
        for family in ("eval", "bench", "profile"):
            for command in plan[family]:
                print(f"{family}: {' '.join(command)}")
        print(f"planned commands: {plan['total']}")
        return 0

    report = build(args)
    for name, entry in report["stages"].items():
        marker = "PASS" if entry.get("ok") else "FAIL"
        if name in {"eval", "bench", "profile"}:
            detail = entry.get("label") or f"{len(entry.get('rows') or [])} command(s)"
        elif name == "verifiers":
            detail = (
                f"{entry['rows']} golden row(s), {entry['regressions']} regression(s), "
                f"{entry['fixture_errors']} fixture error(s)"
            )
        elif name == "matrix":
            detail = f"{entry['measured']} measured, {entry['pending']} pending"
        elif name == "paths":
            detail = entry.get("label") or entry["problems"] or "routed ok"
        else:
            detail = entry.get("skipped") or f"{len(entry.get('files') or [])} tracked weight file(s)"
        print(f"{marker}  {name:<9} {detail}")
    summary = report["summary"]
    print(
        f"benchmark suite: {summary['planned_commands']} planned command(s) "
        f"({summary['eval_commands']} eval, {summary['bench_commands']} bench, "
        f"{summary['profile_commands']} profile), {summary['matrix_pending']}/"
        f"{summary['matrix_cells']} matrix cell(s) pending"
    )
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out = args.output_dir / REPORT_NAME
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
