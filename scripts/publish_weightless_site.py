#!/usr/bin/env python3
"""Publish the Weightless site and verify the manifest and gates.

Stages:

* paths      - the model dir must route to D:.
* gitignore  - .gitignore must actually declare *.gguf, *.safetensors, *.bin,
               *.pt, artifacts/ and runs/.
* placeholders - reports and the site payload keep explicit mock/measured
               labels and unmeasured rows stay number-free.
* manifest   - release metadata checksums: metadata files are hashed (and must
               reproduce), while weights/GGUFs are EXCLUDED, never hashed.
* site       - sync_site.py publishes docs/data/benchmarks.js FROM THE REPORTS
               (never bare), then sync_site.py --check must pass. Publishing is
               skipped in --mock and --dry-run with a label.
* pytest     - python -m pytest (labelled in --mock; nesting pytest inside
               pytest would recurse).
* quality    - scripts/check_quality.py --skip-tests.

The report goes under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/publish_weightless_site.py --dry-run
    python scripts/publish_weightless_site.py --mock
    python scripts/publish_weightless_site.py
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
from scripts.audit_quant_manifest import audit_manifest
from scripts.build_release_manifest import build_manifest
from scripts.gate_golden_and_site import placeholder_section
from scripts.gate_storage_and_ledger import gitignore_problems
from scripts.run_full_weightless_release import FIXTURE_RELEASE_MANIFEST
from scripts.run_live_quant_build import drive_problems
from scripts.ship_site_results import pytest_stage
from scripts.verify_release_manifest import resolve_variant_dir

DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.js"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\publish-site")
REPORT_NAME = "publish-weightless-site.json"
VARIANT = "q4_k_m"


def manifest_stage(args: argparse.Namespace) -> dict:
    """Metadata checksums with weights excluded, never hashed."""
    if args.mock:
        return {"mock": True, **audit_manifest(FIXTURE_RELEASE_MANIFEST, None)}
    directory = resolve_variant_dir(args.model_dir, VARIANT)
    if directory is None:
        return {
            "mock": False,
            "ok": False,
            "problems": [f"no manifest-bearing artifact directory for {VARIANT} under {args.model_dir}"],
        }
    try:
        manifest = build_manifest(
            directory,
            task_configs=sorted((REPO_ROOT / "configs" / "tasks").glob("*.yaml")),
            benchmark_dir=args.benchmarks_dir,
        )
    except (OSError, ValueError) as exc:
        return {"mock": False, "ok": False, "problems": [str(exc)]}
    return {"mock": False, **audit_manifest(manifest, directory)}


def build(args: argparse.Namespace, runner=subprocess.run) -> dict:
    path_problems = drive_problems(args.model_dir)
    gitignore_text = (
        "*.gguf\n*.safetensors\n*.bin\n*.pt\nartifacts/\nruns/\n"
        if args.mock
        else (REPO_ROOT / ".gitignore").read_text(encoding="utf-8-sig")
    )
    stages = {
        "paths": {"ok": not path_problems or args.mock, "problems": path_problems},
        "gitignore": {
            "ok": not (ignore_problems := gitignore_problems(gitignore_text)),
            "problems": ignore_problems,
        },
        "placeholders": placeholder_section(args.benchmarks_dir, args.site_data, mock=args.mock),
        "manifest": manifest_stage(args),
        "site": sqsr.site_stage(args, runner),
        "pytest": pytest_stage(args, runner),
        "quality": sqsr.quality_stage(runner),
    }
    return {
        "schema_version": 1,
        "generated_by": "scripts/publish_weightless_site.py",
        "mock": args.mock,
        "stages": stages,
        "ok": all(entry.get("ok") for entry in stages.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Publish the Weightless site and verify the manifest and gates."
    )
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline: no publish, no nested pytest")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        print("[dry-run] no commands run, no files written")
        print(f"publish: {sys.executable} scripts/sync_site.py --reports-dir {args.benchmarks_dir}")
        print(f"check:   {sys.executable} scripts/sync_site.py --check")
        print(f"manifest: metadata checksums of {args.model_dir} ({VARIANT}), weights excluded")
        print(f"pytest:  {sys.executable} -m pytest -q")
        print(f"quality: {sys.executable} scripts/check_quality.py --skip-tests")
        print("gitignore/placeholders: verified read-only")
        return 0

    report = build(args)
    for name, entry in report["stages"].items():
        marker = "PASS" if entry.get("ok") else "FAIL"
        if name == "site":
            detail = ", ".join(
                f"{row['step']}={row.get('exit', row.get('label'))}" for row in entry["rows"]
            )
        elif name == "manifest":
            detail = (
                f"{entry['checksums']} checksum(s), {entry['excluded']} excluded, "
                f"{entry['weights_hashed']} hashed weight(s)"
            )
            if entry.get("problems"):
                detail += f"; problems: {entry['problems'][:3]}"
        elif name in {"pytest", "quality"}:
            if entry.get("label"):
                detail = entry["label"]
            elif "exit" in entry:
                detail = f"exit={entry['exit']}"
            else:
                detail = entry.get("problem") or "no result"
        elif name == "placeholders":
            detail = f"{entry['payloads']} payload(s), {len(entry['problems'])} problem(s)"
        elif name == "gitignore":
            detail = entry["problems"] or "all patterns declared"
        else:
            detail = entry["problems"] or "routed ok"
        print(f"{marker}  {name:<12} {detail}")
    print("weightless site published" if report["ok"] else "weightless site FAILED")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
