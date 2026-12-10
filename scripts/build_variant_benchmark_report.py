#!/usr/bin/env python3
"""Aggregate evaluation, tier runs and quant profiles per variant.

For every requested variant (q4_k_m, q8_0) the report collects:

* eval   - the golden metrics per task: verifier pass, exact match,
           structural match, format validity and safety compliance, as rates
           over the golden fixtures after think/fence stripping and the task
           verifier (single line, length, no backticks/fences, blocked
           substrings, allow-listed first token, JSON keys/types/closed
           schema, regex compile plus example cases).
* tiers  - each hardware tier as measured (metrics from the newest measured
           report) or an explicit pending/unmeasured label.
* profile - the newest profile figures for the variant, or an unmeasured
           label when no report recorded them.

The bench and profile commands that a live run would execute are included in
the report. Heavy data stays on D:; the report is written under the
benchmarks dir.

Usage:
    python scripts/build_variant_benchmark_report.py --dry-run
    python scripts/build_variant_benchmark_report.py --mock --benchmarks-dir C:\\temp\\r
    python scripts/build_variant_benchmark_report.py --tasks cli_helper --variants q4_k_m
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

from scripts import run_eval_parity_suite as reps
from scripts import sync_quant_site_results as sqsr
from scripts.check_quant_drift import newest_figures, quant_deltas
from scripts.run_live_quant_build import drive_problems

TASKS = ("cli_helper", "json_formatter", "regex_builder")
VARIANTS = ("q4_k_m", "q8_0")
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_OLLAMA_DIR = Path(r"D:\OllamaModels")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
REPORT_NAME = "variant-benchmark-report.json"
METRIC_KEYS = (
    "verifier_pass_rate",
    "exact_match_rate",
    "structural_match_rate",
    "format_valid_rate",
    "safety_compliance_rate",
)


def eval_section(tasks: list[str], variants: list[str]) -> dict:
    section = {}
    for variant in variants:
        per_task = {}
        for task in tasks:
            rows = reps.load_golden(GOLDEN_DIR / f"{task}.jsonl")
            entry = reps.score_task(task, [variant], rows, {})
            counts = entry["variants"][variant]
            per_task[task] = {
                **{key: counts[key] for key in METRIC_KEYS},
                "cases": counts["cases"],
                "source": counts["source"],
                "fixture_errors": entry["fixture_errors"],
            }
        section[variant] = per_task
    return section


def tier_section(benchmarks_dir: Path, tiers: list[str], variants: list[str], *, mock: bool) -> dict:
    matrix = sqsr.results_matrix(benchmarks_dir, tiers, variants, mock=mock)
    section: dict = {variant: {} for variant in variants}
    for key, cell in matrix["cells"].items():
        tier, variant = key.rsplit(":", 1)
        if cell["measured"]:
            section[variant][tier] = {"status": "measured", "report": cell["report"], "metrics": cell["metrics"]}
        else:
            section[variant][tier] = {"status": "pending", "label": cell["label"]}
    return section


def profile_section(benchmarks_dir: Path, variants: list[str], *, mock: bool) -> dict:
    figures = {} if mock else newest_figures(benchmarks_dir)
    section = {}
    for variant in variants:
        entry = figures.get(variant.upper()) or figures.get(variant)
        if entry is None:
            section[variant] = {"status": "pending", "label": f"unmeasured: no profile report for {variant}"}
        else:
            section[variant] = {"status": "measured", **entry}
    return {
        "variants": section,
        "deltas": quant_deltas(figures, [variant.upper() for variant in variants]),
    }


def command_matrix(args: argparse.Namespace) -> dict:
    """The commands a live run would execute, built without running anything."""
    python = sys.executable
    bench = [
        [
            python, str(REPO_ROOT / "scripts" / "bench_targets.py"),
            "--test-data", str(GOLDEN_DIR / "cli_helper.jsonl"),
            "--target-group", tier,
            "--report-dir", str(args.benchmarks_dir),
        ]
        for tier in args.tiers
    ]
    profile = [
        [
            python, str(REPO_ROOT / "scripts" / "profile_quants.py"),
            "--quant", variant,
            "--tasks", ",".join(args.tasks),
            "--report-dir", str(args.benchmarks_dir),
        ]
        for variant in args.variants
    ]
    return {"bench": bench, "profile": profile}


def build(args: argparse.Namespace) -> dict:
    commands = command_matrix(args)
    eval_section_data = eval_section(args.tasks, args.variants)
    tiers = tier_section(args.benchmarks_dir, args.tiers, args.variants, mock=args.mock)
    profiles = profile_section(args.benchmarks_dir, args.variants, mock=args.mock)
    path_problems = drive_problems(args.model_dir) + drive_problems(args.ollama_dir)
    fixture_errors = sum(
        len(entry["fixture_errors"])
        for per_task in eval_section_data.values()
        for entry in per_task.values()
    )
    pending = sum(
        1 for variant in tiers.values() for cell in variant.values() if cell["status"] == "pending"
    )
    cells = sum(len(variant) for variant in tiers.values())
    return {
        "schema_version": 1,
        "generated_by": "scripts/build_variant_benchmark_report.py",
        "mock": args.mock,
        "tasks": args.tasks,
        "variants": args.variants,
        "tiers": args.tiers,
        "paths": {
            "ok": not path_problems or args.mock,
            "problems": path_problems,
            "label": "mock: C: paths allowed for tests" if args.mock and path_problems else None,
        },
        "eval": eval_section_data,
        "tier_cells": tiers,
        "profile": profiles,
        "commands": commands,
        "summary": {
            "variants": len(args.variants),
            "tasks": len(args.tasks),
            "tier_cells": cells,
            "measured_tier_cells": cells - pending,
            "pending_tier_cells": pending,
            "fixture_errors": fixture_errors,
        },
        "ok": (not path_problems or args.mock) and fixture_errors == 0,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate evaluation, tier runs and quant profiles per variant."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--variants", default="q4_k_m,q8_0")
    parser.add_argument("--tiers", default=",".join(sqsr.TIERS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ollama-dir", type=Path, default=DEFAULT_OLLAMA_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--mock", action="store_true", help="offline deterministic report")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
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
        print(f"paths: model_dir={args.model_dir} ollama_dir={args.ollama_dir}")
        print(f"eval: golden metrics for {args.tasks} x {args.variants}")
        print(f"tiers: {args.tiers} x {args.variants}")
        print(f"profile: {args.variants}")
        print(f"report: {args.benchmarks_dir / REPORT_NAME}")
        return 0

    report = build(args)
    for variant in args.variants:
        eval_rates = ", ".join(
            f"{task}:verifier={entry['verifier_pass_rate']}"
            for task, entry in report["eval"][variant].items()
        )
        tier_states = ", ".join(
            f"{tier}={cell['status']}" for tier, cell in report["tier_cells"][variant].items()
        )
        profile = report["profile"]["variants"][variant]
        print(
            f"{variant:<7} eval[{eval_rates}] tiers[{tier_states}] "
            f"profile={profile['status']}"
        )
    summary = report["summary"]
    print(
        f"variant report: {summary['tier_cells']} tier cell(s), "
        f"{summary['measured_tier_cells']} measured, {summary['pending_tier_cells']} pending, "
        f"{summary['fixture_errors']} fixture error(s)"
    )
    args.benchmarks_dir.mkdir(parents=True, exist_ok=True)
    out = args.benchmarks_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
