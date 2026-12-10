#!/usr/bin/env python3
"""Run the tier and quantization benchmark matrix and write JSON + Markdown.

Stages:

* paths     - --model-dir and --ollama-dir must route to D: (a C: path fails;
              --mock allows it with a label for tests only).
* verifiers - the golden fixtures per task are gated after think/fence
              stripping (one line, length cap, no backticks/fences, blocked
              substrings, allow-listed first token, JSON keys/types/closed
              schema, regex compile plus example cases).
* bench     - one bench_targets.py command per hardware tier.
* profile   - one profile_quants.py command per variant.
* matrix    - tier x variant cells: measured metrics from the newest measured
              report, or an explicit pending/unlabelled-free label.
* reports   - the run is written as tier-quant-report.json and .md under the
              benchmarks dir; --dry-run writes nothing.
* git       - no weight file is tracked.

Usage:
    python scripts/run_tier_quant_benchmarks.py --dry-run
    python scripts/run_tier_quant_benchmarks.py --mock
    python scripts/run_tier_quant_benchmarks.py --tasks cli_helper --variants q4_k_m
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

TASKS = ("cli_helper", "json_formatter", "regex_builder")
VARIANTS = ("q4_k_m", "q8_0")
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_OLLAMA_DIR = Path(r"D:\OllamaModels")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
JSON_NAME = "tier-quant-report.json"
MD_NAME = "tier-quant-report.md"


def command_matrix(args: argparse.Namespace) -> dict:
    """The exact bench/profile commands for the requested tiers, variants, tasks."""
    python = sys.executable
    tasks = ",".join(args.tasks)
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
            "--tasks", tasks,
            "--report-dir", str(args.benchmarks_dir),
        ]
        for variant in args.variants
    ]
    return {"bench": bench, "profile": profile}


def verifier_stage(tasks: list[str]) -> dict:
    result = evaluate_golden(tasks, GOLDEN_DIR, {})
    return {
        "ok": result["ok"],
        "per_task": {
            task: {"rows": entry.get("rows", 0), "regressions": entry.get("regressions", 0)}
            for task, entry in result["per_task"].items()
        },
        "fixture_errors": result["fixture_errors"],
        "regressions": result["regression_count"],
    }


def execute(name: str, commands: list[list[str]], *, mock: bool, runner) -> dict:
    if mock:
        return {
            "ok": True,
            "mock": True,
            "label": f"unmeasured: {name} not run in mock mode",
            "commands": commands,
        }
    rows = []
    problems = []
    for command in commands:
        try:
            completed = runner(command, cwd=REPO_ROOT, check=False)
            exit_code = completed.returncode
        except (OSError, subprocess.SubprocessError) as exc:
            rows.append({"exit": None, "command": command, "label": f"unmeasured: could not run ({exc})"})
            problems.append(str(exc))
            continue
        rows.append({"exit": exit_code, "command": command})
        if exit_code != 0:
            problems.append(f"{Path(command[1]).name} exited {exit_code}")
    return {"ok": not problems, "mock": False, "rows": rows, "problems": problems}


def render_markdown(report: dict) -> str:
    matrix = report["stages"]["matrix"]
    lines = [
        "# Tier and quant benchmark report",
        "",
        f"- Mock: {'yes' if report['mock'] else 'no'}",
        f"- Variants: {', '.join(report['variants'])}",
        f"- Tasks: {', '.join(report['tasks'])}",
        f"- Ready: {'yes' if report['ok'] else 'no'}",
        "",
        "## Tier x variant matrix",
        "",
        "| Tier | Variant | Status | Detail |",
        "| --- | --- | --- | --- |",
    ]
    for cell_key, cell in matrix["cells"].items():
        tier, variant = cell_key.rsplit(":", 1)
        if cell["measured"]:
            metrics = ", ".join(f"{name}={value}" for name, value in cell["metrics"].items())
            lines.append(f"| {tier} | {variant} | measured | {metrics} |")
        else:
            lines.append(f"| {tier} | {variant} | pending | {cell['label']} |")
    lines.extend(
        [
            "",
            f"Measured cells: {matrix['measured']} | pending cells: {matrix['pending']}",
            "",
            "## Task verifiers",
            "",
            "| Task | Golden rows | Regressions |",
            "| --- | ---: | ---: |",
        ]
    )
    for task, entry in report["stages"]["verifiers"]["per_task"].items():
        lines.append(f"| {task} | {entry['rows']} | {entry['regressions']} |")
    lines.append("")
    return "\n".join(lines)


def build(args: argparse.Namespace, runner=subprocess.run) -> dict:
    if not isinstance(args.tasks, list):
        args.tasks = [item.strip() for item in str(args.tasks).split(",") if item.strip()]
    if not isinstance(args.variants, list):
        args.variants = [item.strip().casefold() for item in str(args.variants).split(",") if item.strip()]
    if not isinstance(args.tiers, list):
        args.tiers = [item.strip() for item in str(args.tiers).split(",") if item.strip()]
    commands = command_matrix(args)
    path_problems = drive_problems(args.model_dir) + drive_problems(args.ollama_dir)
    stages = {
        "paths": {
            "ok": not path_problems or args.mock,
            "problems": path_problems,
            "label": "mock: C: paths allowed for tests" if args.mock and path_problems else None,
        },
        "verifiers": verifier_stage(args.tasks),
        "bench": execute("bench", commands["bench"], mock=args.mock, runner=runner),
        "profile": execute("profile", commands["profile"], mock=args.mock, runner=runner),
        "matrix": sqsr.results_matrix(args.benchmarks_dir, args.tiers, args.variants, mock=args.mock),
        "git": {"ok": True, "skipped": "mock", "files": []} if args.mock else check_git(REPO_ROOT),
    }
    return {
        "schema_version": 1,
        "generated_by": "scripts/run_tier_quant_benchmarks.py",
        "mock": args.mock,
        "tasks": args.tasks,
        "variants": args.variants,
        "tiers": args.tiers,
        "stages": stages,
        "ok": all(entry.get("ok") for entry in stages.values()),
    }


def write_reports(report: dict, directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / JSON_NAME
    md_path = directory / MD_NAME
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the tier and quant benchmark matrix."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--variants", default="q4_k_m,q8_0")
    parser.add_argument("--tiers", default=",".join(sqsr.TIERS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ollama-dir", type=Path, default=DEFAULT_OLLAMA_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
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
        print(f"paths: model_dir={args.model_dir} ollama_dir={args.ollama_dir}")
        commands = command_matrix(args)
        for command in commands["bench"]:
            print("bench:", " ".join(command))
        for command in commands["profile"]:
            print("profile:", " ".join(command))
        print(f"reports: {args.benchmarks_dir / JSON_NAME}, {args.benchmarks_dir / MD_NAME}")
        return 0

    report = build(args)
    for name, entry in report["stages"].items():
        marker = "PASS" if entry.get("ok") else "FAIL"
        if name in {"bench", "profile"}:
            detail = entry.get("label") or f"{len(entry.get('rows') or [])} command(s)"
        elif name == "verifiers":
            detail = (
                f"{sum(e['rows'] for e in entry['per_task'].values())} golden row(s), "
                f"{entry['regressions']} regression(s), {len(entry['fixture_errors'])} fixture error(s)"
            )
        elif name == "matrix":
            detail = f"{entry['measured']} measured, {entry['pending']} pending"
        elif name == "paths":
            detail = entry.get("label") or entry["problems"] or "routed ok"
        else:
            detail = entry.get("skipped") or f"{len(entry.get('files') or [])} tracked weight file(s)"
        print(f"{marker}  {name:<9} {detail}")
    paths = write_reports(report, args.benchmarks_dir)
    print(f"reports: {paths['json']}, {paths['markdown']}")
    print("tier quant benchmarks complete" if report["ok"] else "tier quant benchmarks FAILED")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
