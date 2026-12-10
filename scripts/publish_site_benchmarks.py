#!/usr/bin/env python3
"""Publish site benchmarks: evaluate, benchmark, manifest, sync, verify.

Stages, in order:

* paths    - the model dir must route to D:; the site data lives in the repo.
* eval     - evaluation with `eval_model.py --compare --parity` plus the
             golden regression set (one command per task).
* bench    - hardware-tier benchmarking into the benchmarks dir.
* profile  - Q8_0 vs Q4_K_M profiling into the benchmarks dir.
* manifest - `build_release_manifest` metadata checksums, with weights/GGUFs
             listed as excluded rather than hashed.
* site     - `sync_site.py` publishes docs/data/benchmarks.js (skipped in
             --mock or --dry-run), then `sync_site.py --check` must pass.
* honesty  - every benchmark report and the site payload keep explicit
             labels, and unmeasured rows never carry numbers.
* git      - no weight file is tracked.

--mock never runs a model or rewrites the site: the evaluation, benchmark
and profiling stages are labelled, and the site check still runs against the
committed data. --dry-run resolves the plan and writes nothing.

Usage:
    python scripts/publish_site_benchmarks.py --dry-run
    python scripts/publish_site_benchmarks.py --mock
    python scripts/publish_site_benchmarks.py --quants q4_k_m --tasks cli_helper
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

from scripts.audit_quant_manifest import audit_manifest
from scripts.check_push_readiness import check_git
from scripts.gate_golden_and_site import placeholder_section
from scripts.run_live_quant_build import drive_problems
from scripts.smoke_test_models import QUANT_MODELS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
VARIANTS = ("q4_k_m", "q8_0")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.js"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\site-publish")
REPORT_NAME = "site-benchmarks-publish.json"
STAGES = ("paths", "eval", "bench", "profile", "manifest", "site", "honesty", "git")
SERVED_MODELS = {
    "q4_k_m": QUANT_MODELS["Q4_K_M"],
    "q8_0": QUANT_MODELS["Q8_0"],
}


def check_paths(model_dir: Path, site_data: Path) -> dict:
    problems = drive_problems(model_dir)
    return {
        "ok": not problems,
        "model_dir": str(model_dir),
        "site_data": str(site_data),
        "site_exists": site_data.is_file(),
        "problems": problems,
    }


def test_data_for(task: str, model_dir: Path) -> Path:
    """The task's held-out rows if the build made them, else the golden set."""
    held_out = model_dir / "build" / task / "test.jsonl"
    return held_out if held_out.is_file() else GOLDEN_DIR / f"{task}.jsonl"


def stage_command(name: str, args: argparse.Namespace, task: str) -> list[str]:
    python = sys.executable
    if name == "eval":
        return [
            python, str(REPO_ROOT / "scripts" / "eval_model.py"),
            "--task-config", str(TASKS_DIR / f"{task}.yaml"),
            "--test-data", str(test_data_for(task, args.model_dir)),
            "--compare", "--parity",
            "--golden", str(GOLDEN_DIR / f"{task}.jsonl"),
            "--candidate", f"{args.quants[0]}={SERVED_MODELS[args.quants[0]]}",
            "--out-json", str(args.benchmarks_dir / f"eval-{task}.json"),
            "--out-md", str(args.benchmarks_dir / f"eval-{task}.md"),
        ]
    if name == "bench":
        return [
            python, str(REPO_ROOT / "scripts" / "bench_targets.py"),
            "--test-data", str(test_data_for(task, args.model_dir)),
            "--report-dir", str(args.benchmarks_dir),
        ]
    return [python, str(REPO_ROOT / "scripts" / "profile_quants.py")]


def heavy_stage(
    name: str,
    tasks: list[str],
    args: argparse.Namespace,
    runner=subprocess.run,
) -> dict:
    """Run a real heavy stage, or label it in --mock."""
    commands = {task: stage_command(name, args, task) for task in tasks}
    if args.mock:
        return {
            "ok": True,
            "mock": True,
            "label": f"unmeasured: {name} not run in mock mode",
            "commands": commands,
        }
    rows = []
    problems = []
    for task, command in commands.items():
        try:
            completed = runner(command, cwd=REPO_ROOT, check=False)
            exit_code = completed.returncode
        except (OSError, subprocess.SubprocessError) as exc:
            rows.append({"task": task, "exit": None, "command": command, "label": f"unmeasured: could not run ({exc})"})
            problems.append(f"{task}: {exc}")
            continue
        rows.append({"task": task, "exit": exit_code, "command": command})
        if exit_code != 0:
            problems.append(f"{task}: {name} exited {exit_code}")
    return {"ok": not problems, "mock": False, "rows": rows, "problems": problems}


FIXTURE_MANIFEST: dict = {
    "schema_version": 1,
    "checksums": [{"path": "config.json", "sha256": "a" * 64, "bytes": 2}],
    "excluded_files": [
        {"path": "model.gguf", "reason": "GGUF weights"},
        {"path": "adapter.safetensors", "reason": "safetensors weights"},
    ],
    "weights": [],
    "benchmarks": [],
}


def manifest_stage(args: argparse.Namespace) -> dict:
    """Metadata checksums with weights excluded, never hashed."""
    if args.mock:
        result = audit_manifest(FIXTURE_MANIFEST, None)
        return {"mock": True, **result}
    from scripts.build_release_manifest import build_manifest

    artifact_dir = args.model_dir / "artifacts" / "student-multi-v6" / args.quants[0]
    try:
        manifest = build_manifest(
            artifact_dir,
            task_configs=[TASKS_DIR / f"{task}.yaml" for task in TASKS],
            benchmark_dir=args.benchmarks_dir,
        )
    except (OSError, ValueError) as exc:
        return {"ok": False, "mock": False, "problems": [str(exc)]}
    return {"mock": False, **audit_manifest(manifest, None)}


def site_stage(
    args: argparse.Namespace, runner=subprocess.run
) -> dict:
    """Publish (real runs only) then verify with --check."""
    rows = []
    problems = []
    commands = []
    if not args.mock and not args.dry_run:
        publish = [sys.executable, str(REPO_ROOT / "scripts" / "sync_site.py")]
        if getattr(args, "benchmarks_dir", None) is not None:
            # Never publish bare: that wipes the measured payload with a sample.
            publish += ["--reports-dir", str(args.benchmarks_dir)]
        commands.append(("publish", publish))
    commands.append(("check", [sys.executable, str(REPO_ROOT / "scripts" / "sync_site.py"), "--check"]))
    for name, command in commands:
        try:
            completed = runner(command, cwd=REPO_ROOT, check=False)
            exit_code = completed.returncode
        except (OSError, subprocess.SubprocessError) as exc:
            rows.append({"step": name, "exit": None, "command": command, "label": f"unmeasured: could not run ({exc})"})
            problems.append(f"{name}: {exc}")
            continue
        rows.append({"step": name, "exit": exit_code, "command": command})
        if exit_code != 0:
            problems.append(f"{name}: sync_site exited {exit_code}")
    return {"ok": not problems, "rows": rows, "problems": problems}


def honesty_stage(args: argparse.Namespace) -> dict:
    return placeholder_section(args.benchmarks_dir, args.site_data, mock=args.mock)


def git_stage(args: argparse.Namespace) -> dict:
    if args.mock:
        return {"ok": True, "skipped": "mock", "files": []}
    return check_git(REPO_ROOT)


def build(args: argparse.Namespace, runner=subprocess.run) -> dict:
    stages = {
        "paths": check_paths(args.model_dir, args.site_data),
        "eval": heavy_stage("eval", args.tasks, args, runner),
        "bench": heavy_stage("bench", args.tasks, args, runner),
        "profile": heavy_stage("profile", args.tasks, args, runner),
        "manifest": manifest_stage(args),
        "site": site_stage(args, runner),
        "honesty": honesty_stage(args),
        "git": git_stage(args),
    }
    return {
        "schema_version": 1,
        "generated_by": "scripts/publish_site_benchmarks.py",
        "mock": args.mock,
        "quants": args.quants,
        "tasks": args.tasks,
        "stages": stages,
        "ok": all(entry.get("ok") for entry in stages.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Publish site benchmarks end to end."
    )
    parser.add_argument("--quants", default="q4_k_m,q8_0")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline: no model calls, no site rewrite")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.quants = [item.strip().casefold() for item in args.quants.split(",") if item.strip()]
    args.tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in args.quants if item not in VARIANTS] + [
        item for item in args.tasks if item not in TASKS
    ]
    if unknown:
        parser.error(f"unknown quant or task: {unknown}")

    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        print(f"paths: model_dir={args.model_dir} site_data={args.site_data}")
        for task in args.tasks:
            print(f"eval: {task} -> eval_model --compare --parity ({test_data_for(task, args.model_dir)})")
            print(f"bench: {task} -> bench_targets -> {args.benchmarks_dir}")
        print("profile: profile_quants -> benchmarks dir")
        print(f"manifest: metadata checksums for {args.quants} (weights excluded)")
        print("site: sync_site publish would be skipped; sync_site --check will run")
        print(f"honesty: {args.benchmarks_dir} and {args.site_data}")
        return 0

    report = build(args)
    for name, entry in report["stages"].items():
        marker = "PASS" if entry.get("ok") else "FAIL"
        if name in {"eval", "bench", "profile"}:
            detail = entry.get("label") or ", ".join(
                f"{row['task']}={row['exit']}" for row in entry.get("rows") or []
            )
        elif name == "paths":
            detail = "; ".join(entry["problems"]) or f"model dir routed ok; site exists={entry['site_exists']}"
        elif name == "manifest":
            detail = (
                f"{entry['checksums']} checksum(s), {entry['excluded']} excluded, "
                f"{entry['weights_hashed']} hashed weight(s)"
            )
            if entry.get("problems"):
                detail += f"; problems: {entry['problems']}"
        elif name == "site":
            detail = ", ".join(f"{row['step']}={row['exit']}" for row in entry["rows"])
        elif name == "honesty":
            detail = f"{entry['payloads']} payload(s), {len(entry['problems'])} problem(s)"
        else:
            detail = entry.get("skipped") or f"{len(entry.get('files') or [])} tracked weight file(s)"
        print(f"{marker}  {name:<9} {detail}")
    print("site benchmarks published" if report["ok"] else "site benchmarks FAILED")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
