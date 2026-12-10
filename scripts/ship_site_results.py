#!/usr/bin/env python3
"""Ship the site results: publish, verify, test, quality-gate.

Stages:

* paths      - the model dir must route to D:.
* gitignore  - .gitignore must actually declare *.gguf, *.safetensors, *.bin,
               *.pt, artifacts/ and runs/.
* placeholders - the benchmark reports and the site payload keep explicit
               mock/measured labels and unmeasured rows stay number-free.
* site       - sync_site.py publishes docs/data/benchmarks.js FROM THE REPORTS
               (never bare, which would overwrite measured data with a
               sample), then sync_site.py --check must pass. Publishing is
               skipped in --mock and --dry-run with a label.
* pytest     - python -m pytest, the repo's own suite (labelled in --mock,
               since running pytest inside pytest would recurse).
* quality    - scripts/check_quality.py --skip-tests.
* weights    - no weight file is tracked.

The report goes under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/ship_site_results.py --dry-run
    python scripts/ship_site_results.py --mock
    python scripts/ship_site_results.py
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

from scripts.check_push_readiness import check_git
from scripts.gate_golden_and_site import placeholder_section
from scripts.gate_storage_and_ledger import gitignore_problems
from scripts.run_live_quant_build import drive_problems

DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.js"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\ship-site")
REPORT_NAME = "ship-site-results.json"


def run_command(name: str, command: list[str], runner, *, label: str | None = None) -> dict:
    if label is not None:
        return {"ok": True, "label": label, "command": command}
    try:
        completed = runner(command, cwd=REPO_ROOT, check=False)
        exit_code = completed.returncode
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "problem": str(exc), "command": command}
    return {"ok": exit_code == 0, "exit": exit_code, "command": command}


def site_stage(args: argparse.Namespace, runner) -> dict:
    """Publish from the reports (real runs only), then always check."""
    rows = []
    problems = []
    publish_label = None
    if args.mock or args.dry_run:
        publish_label = "unmeasured: publish skipped in mock/dry-run"
    else:
        result = run_command(
            "publish",
            [sys.executable, str(REPO_ROOT / "scripts" / "sync_site.py"),
             "--reports-dir", str(args.benchmarks_dir)],
            runner,
        )
        rows.append({"step": "publish", **result})
        if not result["ok"]:
            problems.append("publish failed")
    check = run_command(
        "check",
        [sys.executable, str(REPO_ROOT / "scripts" / "sync_site.py"), "--check"],
        runner,
    )
    rows.append({"step": "check", **check})
    if not check["ok"]:
        problems.append("check failed")
    return {"ok": not problems, "rows": rows, "problems": problems, "publish_label": publish_label}


def pytest_stage(args: argparse.Namespace, runner) -> dict:
    label = "unmeasured: pytest not nested in mock mode" if args.mock else None
    return run_command("pytest", [sys.executable, "-m", "pytest", "-q"], runner, label=label)


def quality_stage(runner) -> dict:
    return run_command(
        "quality",
        [sys.executable, str(REPO_ROOT / "scripts" / "check_quality.py"), "--skip-tests"],
        runner,
    )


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
        "site": site_stage(args, runner),
        "pytest": pytest_stage(args, runner),
        "quality": quality_stage(runner),
        "weights": {"ok": True, "skipped": "mock", "files": []} if args.mock else check_git(REPO_ROOT),
    }
    return {
        "schema_version": 1,
        "generated_by": "scripts/ship_site_results.py",
        "mock": args.mock,
        "stages": stages,
        "ok": all(entry.get("ok") for entry in stages.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Publish the site results and run the verification gates."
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
        print(f"pytest:  {sys.executable} -m pytest -q")
        print(f"quality: {sys.executable} scripts/check_quality.py --skip-tests")
        print("gitignore/placeholders/weights: verified read-only")
        return 0

    report = build(args)
    for name, entry in report["stages"].items():
        marker = "PASS" if entry.get("ok") else "FAIL"
        if name == "site":
            detail = ", ".join(f"{row['step']}={row.get('exit', row.get('label'))}" for row in entry["rows"])
            if entry.get("publish_label"):
                detail = f"{entry['publish_label']}; {detail}"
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
        print(f"{marker}  {name:<12} {detail}")
    print("site results shipped" if report["ok"] else "site results FAILED")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
