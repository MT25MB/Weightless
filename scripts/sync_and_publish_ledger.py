#!/usr/bin/env python3
"""Sync the benchmark ledger to the site and publish it safely.

Stages:

* paths      - the model dir must route to D:.
* tiers      - each of the four hardware tiers is accounted for in the site
               payload: measured, or unmeasured with an explicit label and
               no numbers. An absent tier is labelled, never invented.
* placeholders - reports and the site payload keep explicit mock/measured
               labels and unmeasured rows stay number-free.
* manifest   - release metadata checksums: metadata files are hashed (and
               must reproduce), while weights/GGUFs are EXCLUDED, never hashed.
* site       - sync_site.py publishes the payload FROM THE REPORTS (never
               bare), then sync_site.py --check must pass. Publishing is
               skipped in --mock and --dry-run with a label.
* pytest     - python -m pytest (labelled in --mock to avoid nesting).
* quality    - scripts/check_quality.py --skip-tests.
* weights    - no weight file is tracked.

The report goes under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/sync_and_publish_ledger.py --dry-run
    python scripts/sync_and_publish_ledger.py --mock
    python scripts/sync_and_publish_ledger.py --quants q4_k_m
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
from scripts.gate_golden_and_site import placeholder_section
from scripts.gate_site_publish import HARDWARE_TIERS, load_js_payload, tier_coverage
from scripts.publish_weightless_site import manifest_stage
from scripts.run_live_quant_build import drive_problems
from scripts.ship_site_results import pytest_stage

VARIANTS = ("q4_k_m", "q8_0")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.js"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\ledger-publish")
REPORT_NAME = "sync-publish-ledger.json"


def build(args: argparse.Namespace, runner=subprocess.run) -> dict:
    if not isinstance(args.quants, list):
        args.quants = [item.strip().casefold() for item in str(args.quants).split(",") if item.strip()]
    path_problems = drive_problems(args.model_dir)
    payload = None if args.mock else load_js_payload(args.site_data)
    tiers = tier_coverage(payload) if payload is not None else {
        "ok": True,
        "label": "unmeasured: tier coverage verified by its own suite in mock mode",
        "tiers": {tier: {"status": "unmeasured", "label": "mock"} for tier in HARDWARE_TIERS},
        "problems": [],
    }
    stages = {
        "paths": {"ok": not path_problems or args.mock, "problems": path_problems},
        "tiers": tiers,
        "placeholders": placeholder_section(args.benchmarks_dir, args.site_data, mock=args.mock),
        "manifest": manifest_stage(args),
        "site": sqsr.site_stage(args, runner),
        "pytest": pytest_stage(args, runner),
        "quality": sqsr.quality_stage(runner),
        "weights": {"ok": True, "skipped": "mock", "files": []} if args.mock else check_git(REPO_ROOT),
    }
    return {
        "schema_version": 1,
        "generated_by": "scripts/sync_and_publish_ledger.py",
        "mock": args.mock,
        "quants": args.quants,
        "stages": stages,
        "ok": all(entry.get("ok") for entry in stages.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync the benchmark ledger to the site and publish it safely."
    )
    parser.add_argument("--quants", default="q4_k_m,q8_0")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline: no publish, no nested pytest")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.quants = [item.strip().casefold() for item in args.quants.split(",") if item.strip()]
    unknown = [item for item in args.quants if item not in VARIANTS]
    if unknown:
        parser.error(f"unknown quant: {unknown}")

    if args.dry_run:
        print("[dry-run] no commands run, no files written")
        print(f"tiers: {', '.join(HARDWARE_TIERS)}")
        print(f"publish: {sys.executable} scripts/sync_site.py --reports-dir {args.benchmarks_dir}")
        print(f"check:   {sys.executable} scripts/sync_site.py --check")
        print(f"manifest: metadata checksums of {args.model_dir} (weights excluded)")
        print(f"pytest:  {sys.executable} -m pytest -q")
        print(f"quality: {sys.executable} scripts/check_quality.py --skip-tests")
        return 0

    report = build(args)
    for name, entry in report["stages"].items():
        marker = "PASS" if entry.get("ok") else "FAIL"
        if name == "tiers":
            detail = entry.get("label") or "; ".join(
                f"{tier}={value['status']}" for tier, value in entry["tiers"].items()
            )
        elif name == "manifest":
            detail = (
                f"{entry['checksums']} checksum(s), {entry['excluded']} excluded, "
                f"{entry['weights_hashed']} hashed weight(s)"
            )
        elif name == "site":
            detail = ", ".join(
                f"{row['step']}={row.get('exit', row.get('label'))}" for row in entry["rows"]
            )
        elif name in {"pytest", "quality"}:
            if entry.get("label"):
                detail = entry["label"]
            elif "exit" in entry:
                detail = f"exit={entry['exit']}"
            else:
                detail = entry.get("problem") or "no result"
        elif name == "placeholders":
            detail = f"{entry['payloads']} payload(s), {len(entry['problems'])} problem(s)"
        elif name == "paths":
            detail = entry["problems"] or "routed ok"
        else:
            detail = entry.get("skipped") or f"{len(entry.get('files') or [])} tracked weight file(s)"
        print(f"{marker}  {name:<12} {detail}")
    print("ledger published" if report["ok"] else "ledger publish FAILED")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
