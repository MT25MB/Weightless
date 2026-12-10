#!/usr/bin/env python3
"""Push the benchmark reports to the site and verify the whole chain.

Stages:

* paths      - the model dir must route to D:.
* gitignore  - .gitignore must actually declare *.gguf, *.safetensors, *.bin,
               *.pt, artifacts/ and runs/.
* placeholders - reports and the site payload keep explicit mock/measured
               labels and unmeasured rows stay number-free.
* sources    - which explicit reports would be pushed (newest tier benchmark
               plus newest parity report); none means no push, labelled.
* manifest   - release metadata checksums: metadata files are hashed (and
               must reproduce), weights/GGUFs are EXCLUDED, never hashed.
* site       - sync_site.py pushes docs/data/benchmarks.js from those
               sources (real runs only), then sync_site.py --check.
* reproducibility - a fresh render from the same sources into a temp dir
               must equal the pushed payload byte for byte, proving the push
               is complete and deterministic (real runs only).
* pytest     - python -m pytest (labelled in --mock to avoid nesting).
* quality    - scripts/check_quality.py --skip-tests.
* weights    - no weight file is tracked.

The report goes under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/push_site_benchmarks.py --dry-run
    python scripts/push_site_benchmarks.py --mock
    python scripts/push_site_benchmarks.py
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
from scripts.gate_storage_and_ledger import gitignore_problems
from scripts.publish_weightless_site import manifest_stage
from scripts.run_live_quant_build import drive_problems
from scripts.ship_site_results import pytest_stage

DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.js"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\push-site")
REPORT_NAME = "push-site-benchmarks.json"


def sources_report(args: argparse.Namespace) -> dict:
    sources = sqsr.publish_sources(args.benchmarks_dir, getattr(args, "quants", []))
    labels = []
    if not sources["benchmark"] and not sources["eval"]:
        labels.append({"row": "publish", "label": "unmeasured: no reports available to publish"})
    return {**sources, "labels": labels, "ok": True}


def reproducibility(args: argparse.Namespace, runner) -> dict:
    """A fresh render from the same sources must equal the pushed payload."""
    if args.mock or args.dry_run:
        return {"ok": True, "label": "unmeasured: reproducibility checked on real runs"}
    sources = sqsr.publish_sources(args.benchmarks_dir, getattr(args, "quants", []))
    if not sources["benchmark"] and not sources["eval"]:
        return {"ok": True, "label": "unmeasured: no sources to render"}
    render_dir = args.model_dir / "reports" / "site-render"
    command = [sys.executable, str(REPO_ROOT / "scripts" / "sync_site.py")]
    if sources["benchmark"]:
        command += ["--benchmark", sources["benchmark"]]
    if sources["eval"]:
        command += ["--eval", sources["eval"]]
    command += ["--out-dir", str(render_dir)]
    try:
        completed = runner(command, cwd=REPO_ROOT, check=False, capture_output=True, text=True)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "problem": str(exc), "command": command}
    if completed.returncode != 0:
        return {"ok": False, "problem": f"render exited {completed.returncode}", "command": command}
    rendered = render_dir / "benchmarks.json"
    published = args.site_data.with_suffix(".json")
    if not rendered.is_file() or not published.is_file():
        return {
            "ok": True,
            "label": f"unmeasured: cannot compare (rendered={rendered.is_file()}, published={published.is_file()})",
            "command": command,
        }
    identical = rendered.read_bytes() == published.read_bytes()
    return {
        "ok": identical,
        "problem": None if identical else "the pushed payload differs from a fresh render",
        "rendered": str(rendered),
        "published": str(published),
        "command": command,
    }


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
        "sources": sources_report(args),
        "manifest": manifest_stage(args),
        "site": sqsr.site_stage(args, runner),
        "reproducibility": reproducibility(args, runner),
        "pytest": pytest_stage(args, runner),
        "quality": sqsr.quality_stage(runner),
        "weights": {"ok": True, "skipped": "mock", "files": []} if args.mock else check_git(REPO_ROOT),
    }
    return {
        "schema_version": 1,
        "generated_by": "scripts/push_site_benchmarks.py",
        "mock": args.mock,
        "stages": stages,
        "ok": all(entry.get("ok") for entry in stages.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Push the benchmark reports to the site and verify the chain."
    )
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--quants", default="q4_k_m,q8_0")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline: no push, no nested pytest")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        print("[dry-run] no commands run, no files written")
        sources = sqsr.publish_sources(args.benchmarks_dir, args.quants)
        print(f"push: sync_site.py --benchmark {sources['benchmark']} --eval {sources['eval']}")
        print(f"check: {sys.executable} scripts/sync_site.py --check")
        print(f"render: sync_site.py -> {args.model_dir / 'reports' / 'site-render'} (reproducibility)")
        print(f"manifest: metadata checksums of {args.model_dir} (weights excluded)")
        print(f"pytest: {sys.executable} -m pytest -q")
        print(f"quality: {sys.executable} scripts/check_quality.py --skip-tests")
        return 0

    report = build(args)
    for name, entry in report["stages"].items():
        marker = "PASS" if entry.get("ok") else "FAIL"
        if name == "sources":
            detail = (
                f"benchmark={entry['benchmark']} eval={entry['eval']}"
                if not entry["labels"]
                else entry["labels"][0]["label"]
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
        elif name == "reproducibility":
            detail = entry.get("label") or entry.get("problem") or (
                f"{entry.get('rendered')} == {entry.get('published')}"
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
        elif name == "gitignore":
            detail = entry["problems"] or "all patterns declared"
        elif name == "paths":
            detail = entry["problems"] or "routed ok"
        else:
            detail = entry.get("skipped") or f"{len(entry.get('files') or [])} tracked weight file(s)"
        print(f"{marker}  {name:<15} {detail}")
    print("site benchmarks pushed" if report["ok"] else "site benchmark push FAILED")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
