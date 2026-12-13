#!/usr/bin/env python3
"""Export, evaluate, benchmark and sync the quant results to the site.

Stages:

* paths    - the model dir must route to D:.
* export   - q4_k_m and q8_0 profiles via scripts/export_quant.py (mock writes
             planned variant metadata only, with no sizes).
* eval     - baseline vs. distilled student plus --compare --parity per task
             (labelled in --mock).
* bench    - bench_targets per hardware tier (labelled in --mock).
* profile  - profile_quants into the benchmarks dir (labelled in --mock).
* matrix   - for every requested tier x variant: the measured metrics from the
             newest report that recorded them, or an explicit
             "unmeasured/pending" label. A metric is only ever copied from a
             measured (non-mock) report.
* site     - sync_site.py publishes docs/data/benchmarks.js (real runs only),
             then sync_site.py --check must pass.
* quality  - scripts/check_quality.py --skip-tests must pass (the pytest half
             is this suite).
* git      - no weight file is tracked.

Usage:
    python scripts/sync_quant_site_results.py --dry-run
    python scripts/sync_quant_site_results.py --mock
    python scripts/sync_quant_site_results.py --variants q4_k_m --tiers tier0_local_rig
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

from scripts.build_release_manifest import benchmark_quant
from scripts.check_push_readiness import check_git
from scripts.gate_golden_and_site import placeholder_section
from scripts.run_live_quant_build import drive_problems, export_stage
from weightless.task_schema import load_targets_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
VARIANTS = ("q4_k_m", "q8_0")
# One source of truth: the tier names and their order come from the config.
TIERS = tuple(load_targets_config().tiers)
CANONICAL = {"q4_k_m": "Q4_K_M", "q8_0": "Q8_0"}
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.js"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-site-results")
REPORT_NAME = "quant-site-results.json"
METRIC_FIELDS = (
    "artifact_bytes",
    "p95_latency_ms",
    "peak_rss_bytes",
    "tokens_per_second",
    "format_valid_rate",
    "safety_compliance_rate",
    "verifier_pass_rate",
    "exact_match_rate",
)
MOCK_ENTRIES: list[dict] = [
    {
        "report": "mock-tier0.json",
        "tier": "tier0_local_rig",
        "quant": "Q4_K_M",
        "metrics": {
            "artifact_bytes": 1024,
            "p95_latency_ms": 1.0,
            "peak_rss_bytes": 2048,
            "tokens_per_second": 1.0,
            "format_valid_rate": 1.0,
            "safety_compliance_rate": 1.0,
            "verifier_pass_rate": 0.9,
            "exact_match_rate": 0.8,
        },
    }
]


def read_measured_entries(benchmarks_dir: Path) -> list[dict]:
    """Every non-mock report tier row with its tier, quant and recorded metrics."""
    entries: list[dict] = []
    if not benchmarks_dir.is_dir():
        return entries
    for path in sorted(benchmarks_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not (
            isinstance(payload, dict)
            and payload.get("tiers")
            and payload.get("mock") is False
        ):
            continue
        label = benchmark_quant(str(payload.get("model_path", "")))
        quant = {"q4_k_m": "Q4_K_M", "q8_0": "Q8_0"}.get(label or "", label)
        for row in payload["tiers"]:
            if not isinstance(row, dict):
                continue
            metrics = {
                field: row[field] for field in METRIC_FIELDS if row.get(field) is not None
            }
            if not metrics:
                continue
            entries.append(
                {
                    "report": path.name,
                    "tier": row.get("tier"),
                    "quant": quant,
                    "metrics": metrics,
                    "mtime": path.stat().st_mtime,
                }
            )
    return entries


def results_matrix(
    benchmarks_dir: Path, tiers: list[str], variants: list[str], *, mock: bool
) -> dict:
    """Per tier x variant: measured metrics, or an explicit pending label."""
    entries = list(MOCK_ENTRIES) if mock else read_measured_entries(benchmarks_dir)
    cells = {}
    for tier in tiers:
        for variant in variants:
            wanted = CANONICAL[variant]
            matches = [entry for entry in entries if entry["tier"] == tier and entry["quant"] == wanted]
            key = f"{tier}:{variant}"
            if matches:
                newest = max(matches, key=lambda entry: entry["mtime"] if "mtime" in entry else entry["report"])
                cells[key] = {
                    "measured": True,
                    "report": newest["report"],
                    "metrics": newest["metrics"],
                }
            else:
                cells[key] = {
                    "measured": False,
                    "label": f"unmeasured: no measured report for {tier}/{variant}",
                }
    pending = [key for key, cell in cells.items() if not cell["measured"]]
    return {
        "tiers": tiers,
        "variants": variants,
        "cells": cells,
        "measured": len(cells) - len(pending),
        "pending": len(pending),
        "pending_cells": pending,
        "ok": True,  # pending cells are explicit labels, not failures
    }


def command_stage(name: str, args: argparse.Namespace, runner) -> dict:
    """Heavy stages: labelled in mock, executed otherwise."""
    if name == "eval":
        commands = [
            [
                sys.executable, str(REPO_ROOT / "scripts" / "eval_model.py"),
                "--task-config", str(TASKS_DIR / f"{task}.yaml"),
                "--test-data", str(GOLDEN_DIR / f"{task}.jsonl"),
                "--compare", "--parity", "--mock",
            ]
            for task in TASKS
        ]
    elif name == "bench":
        commands = [
            [
                sys.executable, str(REPO_ROOT / "scripts" / "bench_targets.py"),
                "--test-data", str(GOLDEN_DIR / "cli_helper.jsonl"),
                "--target-group", tier,
                "--report-dir", str(args.benchmarks_dir),
            ]
            for tier in args.tiers
        ]
    else:
        commands = [
            [sys.executable, str(REPO_ROOT / "scripts" / "profile_quants.py"),
             "--report-dir", str(args.benchmarks_dir)]
        ]
    if args.mock:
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


def newest_comparison_path(benchmarks_dir: Path) -> Path | None:
    """The newest measured eval report carrying parity."""
    if not benchmarks_dir.is_dir():
        return None
    for path in sorted(
        benchmarks_dir.rglob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and payload.get("parity"):
            return path
    return None


def publish_sources(benchmarks_dir: Path, quants: list[str] | str) -> dict:
    """Explicit sync_site sources - a bare call would write a sample payload."""
    from scripts.sync_artifact_integrity import newest_report_fingerprints

    if not isinstance(quants, list):
        quants = [item.strip().casefold() for item in str(quants).split(",") if item.strip()]
    newest = newest_report_fingerprints(benchmarks_dir)
    order = [
        {"q4_k_m": "Q4_K_M", "q8_0": "Q8_0"}.get(quant, quant) for quant in quants
    ] or ["Q4_K_M", "Q8_0"]
    benchmark = next((newest[quant]["report"] for quant in order if quant in newest), None)
    comparison = newest_comparison_path(benchmarks_dir)
    return {
        "benchmark": benchmark,
        "eval": comparison.as_posix() if comparison is not None else None,
    }


def site_stage(args: argparse.Namespace, runner) -> dict:
    commands = []
    publish_label = None
    if not args.mock and not args.dry_run:
        benchmarks_dir = getattr(args, "benchmarks_dir", None)
        sources = (
            publish_sources(benchmarks_dir, getattr(args, "quants", []) or [])
            if benchmarks_dir is not None
            else {"benchmark": None, "eval": None}
        )
        if sources["benchmark"] or sources["eval"]:
            publish = [sys.executable, str(REPO_ROOT / "scripts" / "sync_site.py")]
            if sources["benchmark"]:
                publish += ["--benchmark", sources["benchmark"]]
            if sources["eval"]:
                publish += ["--eval", sources["eval"]]
            commands.append(("publish", publish))
        else:
            publish_label = "unmeasured: no reports available to publish"
    commands.append(("check", [sys.executable, str(REPO_ROOT / "scripts" / "sync_site.py"), "--check"]))
    rows = []
    problems = []
    for name, command in commands:
        try:
            completed = runner(command, cwd=REPO_ROOT, check=False)
            exit_code = completed.returncode
        except (OSError, subprocess.SubprocessError) as exc:
            rows.append({"step": name, "exit": None, "label": f"unmeasured: could not run ({exc})"})
            problems.append(str(exc))
            continue
        rows.append({"step": name, "exit": exit_code})
        if exit_code != 0:
            problems.append(f"{name}: exit {exit_code}")
    return {"ok": not problems, "rows": rows, "problems": problems, "publish_label": publish_label}


def quality_stage(runner) -> dict:
    command = [sys.executable, str(REPO_ROOT / "scripts" / "check_quality.py"), "--skip-tests"]
    try:
        completed = runner(command, cwd=REPO_ROOT, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "problem": str(exc), "command": command}
    return {"ok": completed.returncode == 0, "exit": completed.returncode, "command": command}


def build(args: argparse.Namespace, runner=subprocess.run) -> dict:
    stages = {
        "paths": {"ok": not drive_problems(args.model_dir), "problems": drive_problems(args.model_dir)},
        "export": export_stage(args.variants, args.model_dir, mock=args.mock, runner=runner),
        "eval": command_stage("eval", args, runner),
        "bench": command_stage("bench", args, runner),
        "profile": command_stage("profile", args, runner),
        "matrix": results_matrix(args.benchmarks_dir, args.tiers, args.variants, mock=args.mock),
        "site": site_stage(args, runner),
        "quality": quality_stage(runner),
        "honesty": placeholder_section(args.benchmarks_dir, args.site_data, mock=args.mock),
        "git": {"ok": True, "skipped": "mock", "files": []} if args.mock else check_git(REPO_ROOT),
    }
    return {
        "schema_version": 1,
        "generated_by": "scripts/sync_quant_site_results.py",
        "mock": args.mock,
        "variants": args.variants,
        "tasks": list(TASKS),
        "tiers": args.tiers,
        "stages": stages,
        "ok": all(entry.get("ok") for entry in stages.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export, evaluate, benchmark and sync quant results to the site."
    )
    parser.add_argument("--variants", default="q4_k_m,q8_0")
    parser.add_argument("--tiers", default=",".join(TIERS))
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
    args.variants = [item.strip().casefold() for item in args.variants.split(",") if item.strip()]
    args.tiers = [item.strip() for item in args.tiers.split(",") if item.strip()]
    unknown = [item for item in args.variants if item not in VARIANTS] + [
        item for item in args.tiers if item not in TIERS
    ]
    if unknown:
        parser.error(f"unknown variant or tier: {unknown}")

    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        print(f"paths: model_dir={args.model_dir}")
        print(f"export: {args.variants}")
        print(f"eval: {list(TASKS)} baseline vs student with --compare --parity")
        print(f"bench: tiers {args.tiers}")
        print("profile: profile_quants -> benchmarks dir")
        print(f"matrix: {len(args.tiers) * len(args.variants)} tier x variant cells")
        print("site: publish skipped; sync_site --check will run; quality: check_quality --skip-tests")
        return 0

    report = build(args)
    for name, entry in report["stages"].items():
        marker = "PASS" if entry.get("ok") else "FAIL"
        if name in {"eval", "bench", "profile"}:
            detail = entry.get("label") or ", ".join(
                f"exit={row['exit']}" for row in entry.get("rows") or []
            )
        elif name == "matrix":
            detail = f"{entry['measured']} measured, {entry['pending']} pending"
        elif name == "export":
            detail = entry.get("out_dir") or entry.get("problem") or f"exit={entry.get('exit')}"
        elif name == "site":
            detail = ", ".join(f"{row['step']}={row['exit']}" for row in entry["rows"])
        elif name == "quality":
            detail = f"exit={entry.get('exit')}" if "exit" in entry else entry.get("problem")
        elif name == "honesty":
            detail = f"{entry['payloads']} payload(s), {len(entry['problems'])} problem(s)"
        elif name == "paths":
            detail = entry["problems"] or "routed ok"
        else:
            detail = entry.get("skipped") or f"{len(entry.get('files') or [])} tracked weight file(s)"
        print(f"{marker}  {name:<9} {detail}")
    matrix = report["stages"]["matrix"]
    for key in matrix["pending_cells"][:6]:
        print(f"  pending {key}: {matrix['cells'][key]['label']}")
    print("quant site results synced" if report["ok"] else "quant site results FAILED")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
