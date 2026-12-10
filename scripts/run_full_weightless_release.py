#!/usr/bin/env python3
"""The full Weightless release, end to end, composing the verified stages.

Stages:

* paths      - --work-dir and --ollama-dir must route to D: (a C: path fails;
               --mock allows it with a label for tests only).
* teacher    - the Ollama endpoint must serve qwen3.8:27b at num_ctx 2048.
* distill    - scripts/run_multitask_distill.py: generate, filter, split
               80/10/10, one LoRA training run (mock runs deterministic fixtures).
* export     - q4_k_m and q8_0 profiles (mock writes planned metadata only).
* eval       - the golden regression set per task (deterministic gate), plus the
               newest --compare --parity report audited for consistency.
* bench      - the tier x variant matrix: measured metrics or pending labels.
* profile    - profile_quants into the benchmarks dir (labelled in mock).
* manifest   - release metadata checksums with weights EXCLUDED, never hashed.
* site       - sync_site.py publishes the site on real runs, then --check.
* quality    - check_quality.py --skip-tests.
* honesty    - reports and the site payload keep explicit unmeasured labels.
* git        - no weight file is tracked.

Heavy artifacts stay on D:; the report is written under the work dir.

Usage:
    python scripts/run_full_weightless_release.py --dry-run
    python scripts/run_full_weightless_release.py --mock --count 8 --work-dir C:\\temp\\rel
    python scripts/run_full_weightless_release.py --tasks cli_helper --variants q4_k_m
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

from scripts import run_multitask_distill as rmd
from scripts import sync_quant_site_results as sqsr
from scripts.audit_quant_manifest import audit_manifest, audit_parity
from scripts.build_release_manifest import build_manifest
from scripts.check_push_readiness import check_git
from scripts.gate_golden_and_site import evaluate_golden, placeholder_section
from scripts.run_live_quant_build import check_teacher, drive_problems, export_stage

TASKS = ("cli_helper", "json_formatter", "regex_builder")
VARIANTS = ("q4_k_m", "q8_0")
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_WORK_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_OLLAMA_DIR = Path(r"D:\OllamaModels")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.js"
REPORT_NAME = "full-release.json"
FIXTURE_RELEASE_MANIFEST: dict = {
    "checksums": [{"path": "config.json", "sha256": "a" * 64, "bytes": 2}],
    "excluded_files": [{"path": "model.gguf", "reason": "GGUF weights"}],
    "weights": [],
}


def newest_parity_payload(benchmarks_dir: Path) -> dict | None:
    if not benchmarks_dir.is_dir():
        return None
    for path in sorted(benchmarks_dir.rglob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and payload.get("parity"):
            return payload
    return None


def eval_stage(tasks: list[str], benchmarks_dir: Path) -> dict:
    """Golden regression gate plus parity-report consistency."""
    golden = evaluate_golden(tasks, GOLDEN_DIR, {})
    parity_payload = newest_parity_payload(benchmarks_dir)
    if parity_payload is None:
        parity = {"ok": True, "label": "unmeasured: no parity report found"}
    else:
        parity = audit_parity(parity_payload)
    return {
        "ok": golden["ok"] and parity["ok"],
        "golden": {
            "rows": sum(entry.get("rows", 0) for entry in golden["per_task"].values()),
            "fixture_errors": len(golden["fixture_errors"]),
            "regressions": golden["regression_count"],
        },
        "parity": parity,
    }


def manifest_stage(args: argparse.Namespace) -> dict:
    if args.mock:
        result = audit_manifest(FIXTURE_RELEASE_MANIFEST, None)
        return {"mock": True, **result}
    artifact_dir = args.work_dir / "artifacts" / "live-build" / args.variants[0]
    try:
        manifest = build_manifest(
            artifact_dir,
            task_configs=[TASKS_DIR / f"{task}.yaml" for task in TASKS],
            benchmark_dir=args.benchmarks_dir,
        )
    except (OSError, ValueError) as exc:
        return {"ok": False, "mock": False, "problems": [str(exc)]}
    return {"mock": False, **audit_manifest(manifest, None)}


def build(args: argparse.Namespace, runner=subprocess.run) -> dict:
    if not isinstance(args.tasks, list):
        args.tasks = [item.strip() for item in str(args.tasks).split(",") if item.strip()]
    if not isinstance(args.variants, list):
        args.variants = [item.strip().casefold() for item in str(args.variants).split(",") if item.strip()]
    path_problems = drive_problems(args.work_dir) + drive_problems(args.ollama_dir)
    stages: dict = {}
    stages["paths"] = {
        "ok": not path_problems,
        "problems": path_problems,
        "label": "mock: C: paths allowed for tests" if args.mock and path_problems else None,
    }
    if args.mock:
        stages["paths"]["ok"] = True
    stages["teacher"] = check_teacher(mock=args.mock)
    distill_args = argparse.Namespace(
        tasks=args.tasks,
        student_model=None,
        work_dir=args.work_dir,
        ollama_dir=args.ollama_dir,
        count=args.count,
        mock=args.mock,
        dry_run=False,
    )
    stages["distill"] = {
        "ok": rmd.run_build(distill_args, runner=runner)["ok"],
        "mock": args.mock,
    }
    stages["export"] = export_stage(args.variants, args.work_dir, mock=args.mock, runner=runner)
    stages["eval"] = eval_stage(args.tasks, args.benchmarks_dir)
    stages["bench"] = sqsr.results_matrix(
        args.benchmarks_dir, list(sqsr.TIERS), args.variants, mock=args.mock
    )
    stages["profile"] = sqsr.command_stage("profile", args, runner)
    stages["manifest"] = manifest_stage(args)
    stages["site"] = sqsr.site_stage(args, runner)
    stages["quality"] = sqsr.quality_stage(runner)
    stages["honesty"] = placeholder_section(args.benchmarks_dir, args.site_data, mock=args.mock)
    stages["git"] = (
        {"ok": True, "skipped": "mock", "files": []}
        if args.mock
        else check_git(REPO_ROOT)
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/run_full_weightless_release.py",
        "mock": args.mock,
        "tasks": args.tasks,
        "variants": args.variants,
        "work_dir": str(args.work_dir),
        "ollama_dir": str(args.ollama_dir),
        "stages": stages,
        "summary": {name: ("ok" if entry.get("ok") else "failed") for name, entry in stages.items()},
        "ok": all(entry.get("ok") for entry in stages.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the full Weightless release end to end."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--variants", default="q4_k_m,q8_0")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--ollama-dir", type=Path, default=DEFAULT_OLLAMA_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--mock", action="store_true", help="offline deterministic release")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    args.variants = [item.strip().casefold() for item in args.variants.split(",") if item.strip()]
    unknown = [item for item in args.tasks if item not in TASKS] + [
        item for item in args.variants if item not in VARIANTS
    ]
    if unknown:
        parser.error(f"unknown task or variant: {unknown}")
    if args.count < 1:
        parser.error("--count must be >= 1")

    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        print(f"paths: work_dir={args.work_dir} ollama_dir={args.ollama_dir} (D: required unless --mock)")
        print("teacher: qwen3.8:27b via Ollama at num_ctx 2048")
        for task in args.tasks:
            print(f"distill: {task} x {args.count} rows -> filter -> 80/10/10 -> LoRA")
        print(f"export: {args.variants} -> {args.work_dir / 'artifacts' / 'live-build'}")
        print("eval: golden regression per task + newest --compare --parity audit")
        print(f"bench: {len(sqsr.TIERS)} tiers x {len(args.variants)} variants (measured or pending)")
        print("profile: profile_quants -> benchmarks dir")
        print("manifest: metadata checksums, weights excluded")
        print("site: publish on real runs, then sync_site --check; quality: check_quality --skip-tests")
        print("honesty: unmeasured labels audit; git: no tracked weights")
        return 0

    report = build(args)
    for name, entry in report["stages"].items():
        marker = "PASS" if entry.get("ok") else "FAIL"
        if name == "distill":
            detail = "mock run" if entry["mock"] else "executed"
        elif name == "export":
            detail = entry.get("out_dir") or entry.get("problem") or f"exit={entry.get('exit')}"
        elif name == "eval":
            detail = (
                f"golden rows={entry['golden']['rows']} "
                f"fixture_errors={entry['golden']['fixture_errors']} "
                f"regressions={entry['golden']['regressions']} "
                f"parity={'ok' if entry['parity']['ok'] else entry['parity'].get('problems')}"
                + (f" [{entry['parity']['label']}]" if entry["parity"].get("label") else "")
            )
        elif name == "bench":
            detail = f"{entry['measured']} measured, {entry['pending']} pending"
        elif name == "profile":
            detail = entry.get("label") or f"{len(entry.get('rows') or [])} command(s)"
        elif name == "manifest":
            detail = (
                f"{entry['checksums']} checksum(s), {entry['excluded']} excluded, "
                f"{entry['weights_hashed']} hashed weight(s)"
            )
        elif name == "site":
            detail = ", ".join(f"{row['step']}={row['exit']}" for row in entry["rows"])
        elif name == "quality":
            detail = f"exit={entry.get('exit')}" if "exit" in entry else entry.get("problem")
        elif name == "honesty":
            detail = f"{entry['payloads']} payload(s), {len(entry['problems'])} problem(s)"
        elif name == "teacher":
            detail = entry.get("label") or entry.get("problem") or "served"
        else:
            detail = entry.get("label") or entry.get("skipped") or "; ".join(entry.get("problems") or []) or "ok"
        print(f"{marker}  {name:<9} {detail}")
    print("full release complete" if report["ok"] else "full release FAILED")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    out = args.work_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
