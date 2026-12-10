#!/usr/bin/env python3
"""Run parity evaluation and quantization profiling in one command.

Composes the verified pieces instead of reimplementing them:

* parity  - scripts/run_eval_parity_check.py: held-out `--compare --parity`
            against the q8_0 reference and golden regression files per task,
            with think/fence stripping and the deterministic task verifiers
            (single line, length, fences/backticks, blocked substrings,
            allow-listed first token, strict JSON schema, regex assertions).
* profile - scripts/release_site_benchmarks.py's profile stage:
            profile_quants.py for the requested quants into --benchmarks-dir.
            Not run in --mock: labelled unmeasured with the command listed.

Unmeasured baseline/candidate rows keep their "unmeasured:" labels and carry
no numbers. Heavy artifacts route to D: (--work-dir / --ollama-dir); a C:
path fails outside --mock.

Usage:
    python scripts/run_parity_and_quant_eval.py --dry-run
    python scripts/run_parity_and_quant_eval.py --mock
    python scripts/run_parity_and_quant_eval.py --tasks cli_helper \
        --variants q4_k_m,q8_0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import eval_model as em
from scripts import release_site_benchmarks as rsb
from scripts import run_eval_parity_check as rep

TASKS = rep.TASKS
VARIANTS = rep.VARIANTS
DEFAULT_WORK_DIR = rep.DEFAULT_WORK_DIR
DEFAULT_OLLAMA_DIR = rep.DEFAULT_OLLAMA_DIR
DEFAULT_GOLDEN_DIR = rep.DEFAULT_GOLDEN_DIR
DEFAULT_BENCHMARKS_DIR = rsb.DEFAULT_BENCHMARKS_DIR
REPORT_PREFIX = "parity-quant-eval"
REPORT_SUBDIR = Path("reports") / "parity-quant-eval"


def parity_args(args: argparse.Namespace) -> argparse.Namespace:
    """Map the merged CLI onto run_eval_parity_check's namespace."""
    return argparse.Namespace(
        tasks=args.tasks,
        variants=args.variants,
        work_dir=args.work_dir,
        ollama_dir=args.ollama_dir,
        golden_dir=args.golden_dir,
        test_data_dir=args.test_data_dir,
        candidate=list(args.candidate),
        endpoint=args.endpoint,
        seed=args.seed,
        mock=args.mock,
        dry_run=False,
        fail_on_regression=args.fail_on_regression,
    )


def profile_args(args: argparse.Namespace) -> argparse.Namespace:
    """Map the merged CLI onto the release runner's profile stage."""
    return argparse.Namespace(
        quants=rep.selected_variants(args),
        tiers=rsb.TIERS,
        model_dir=args.work_dir,
        benchmarks_dir=args.benchmarks_dir,
        site_data=rsb.DEFAULT_SITE_DATA,
        output_dir=None,
        mock=args.mock,
        dry_run=False,
    )


def resolve_output_dir(args: argparse.Namespace) -> Path:
    return args.work_dir / REPORT_SUBDIR


def build(args: argparse.Namespace, runner=subprocess.run, *, predictor_for=None) -> dict:
    """Run parity evaluation and quantization profiling into one report."""
    parity = rep.build(parity_args(args), predictor_for=predictor_for)
    profile = rsb.profile_stage(profile_args(args), runner)
    return {
        "schema_version": 1,
        "generated_by": "scripts/run_parity_and_quant_eval.py",
        "generated_at": em.utc_timestamp(),
        "mock": bool(args.mock),
        "tasks": rep.selected_tasks(args),
        "variants": rep.selected_variants(args),
        "work_dir": str(args.work_dir),
        "ollama_dir": str(args.ollama_dir),
        "benchmarks_dir": str(args.benchmarks_dir),
        "parity": parity,
        "profile": profile,
        "ok": parity["ok"] and profile["ok"],
    }


def plan(args: argparse.Namespace) -> list[str]:
    """Both halves' resolved plans, with one shared dry-run header."""
    parity = rep.plan(parity_args(args))
    commands = rsb.profile_commands(profile_args(args))
    lines = [
        "[dry-run] no model calls, no files written",
        "== parity evaluation ==",
        *parity[1:],
        "== quantization profile ==",
    ]
    lines.extend(" ".join(command) for command in commands)
    return lines


def markdown(report: dict) -> str:
    profile = report["profile"]
    lines = [
        "# Weightless parity and quantization evaluation",
        "",
        f"- Tasks: {', '.join(report['tasks'])}",
        f"- Variants: {', '.join(report['variants'])}",
        f"- Mode: {'mock' if report['mock'] else 'local'}",
        f"- Result: {'PASS' if report['ok'] else 'FAIL'}",
        "",
        "## Quantization profile",
        "",
    ]
    if profile.get("label"):
        lines.append(f"- {profile['label']}")
    else:
        lines.append(f"- exit: {', '.join(str(row['exit']) for row in profile['rows'])}")
    lines.extend(["", "## Parity evaluation", "", rep.markdown(report["parity"])])
    return "\n".join(lines)


def write_report(
    report: dict, output_dir: Path, now: datetime | None = None
) -> tuple[Path, Path]:
    json_path, md_path = em.timestamped_report_paths(output_dir, REPORT_PREFIX, now)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(markdown(report), encoding="utf-8")
    return json_path, md_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run parity evaluation and quantization profiling together.",
        epilog="Exit code: 1 when either half reports a failure, 2 on invalid input.",
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--ollama-dir", type=Path, default=DEFAULT_OLLAMA_DIR)
    parser.add_argument("--golden-dir", type=Path, default=DEFAULT_GOLDEN_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--test-data-dir", type=Path)
    parser.add_argument("--candidate", action="append", default=[], metavar="VARIANT=MODEL")
    parser.add_argument("--endpoint", default=em.DEFAULT_ENDPOINT)
    parser.add_argument("--seed", type=int, default=em.DEFAULT_SEED)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fail-on-regression", action="store_true")
    return parser


def main(
    argv: list[str] | None = None,
    runner=subprocess.run,
    *,
    predictor_for=None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.dry_run:
            for line in plan(args):
                print(line)
            return 0
        report = build(args, runner, predictor_for=predictor_for)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{'PASS' if report['parity']['ok'] else 'FAIL'}  parity")
    profile = report["profile"]
    detail = profile.get("label") or ", ".join(
        f"exit={row['exit']}" for row in profile.get("rows") or []
    )
    print(f"{'PASS' if profile['ok'] else 'FAIL'}  profile   {detail}")
    output_dir = resolve_output_dir(args)
    json_path, md_path = write_report(report, output_dir)
    print(f"reports: {json_path}, {md_path}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
