#!/usr/bin/env python3
"""Run parity evaluation and hardware-tier benchmarks in one command.

Composes both verified runners instead of reimplementing them:

* parity - scripts/run_eval_parity_check.py: held-out `--compare --parity`
           against the q8_0 reference and golden regression files per task,
           with think/fence stripping and the deterministic task verifiers
           (single line, length, fences/backticks, blocked substrings,
           allow-listed first token, strict JSON schema, regex assertions).
* tiers  - scripts/release_site_benchmarks.py: bench_targets.py per hardware
           tier, profile_quants.py per quant, the tier x quant matrix with
           explicit pending labels, release metadata checksums with weights
           EXCLUDED, site sync/check, pytest and the quality gate.

The combined report records both sub-reports; unmeasured rows keep their
"unmeasured:" labels and carry no numbers. Heavy artifacts route to D:
(--model-dir / --ollama-dir); a C: path fails outside --mock.

Usage:
    python scripts/run_parity_and_tier_bench.py --dry-run
    python scripts/run_parity_and_tier_bench.py --mock
    python scripts/run_parity_and_tier_bench.py --tasks cli_helper \
        --variants q4_k_m,q8_0 --tiers tier0_local_rig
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
TIERS = rsb.TIERS
DEFAULT_MODEL_DIR = rep.DEFAULT_WORK_DIR
DEFAULT_OLLAMA_DIR = rep.DEFAULT_OLLAMA_DIR
DEFAULT_BENCHMARKS_DIR = rsb.DEFAULT_BENCHMARKS_DIR
DEFAULT_SITE_DATA = rsb.DEFAULT_SITE_DATA
DEFAULT_GOLDEN_DIR = rep.DEFAULT_GOLDEN_DIR
REPORT_PREFIX = "parity-tier-bench"
REPORT_SUBDIR = Path("reports") / "parity-tier-bench"


def parity_args(args: argparse.Namespace) -> argparse.Namespace:
    """Map the merged CLI onto run_eval_parity_check's namespace."""
    return argparse.Namespace(
        tasks=args.tasks,
        variants=args.variants,
        work_dir=args.model_dir,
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


def benchmark_args(args: argparse.Namespace) -> argparse.Namespace:
    """Map the merged CLI onto release_site_benchmarks' namespace."""
    return argparse.Namespace(
        quants=args.variants,
        tiers=args.tiers,
        model_dir=args.model_dir,
        benchmarks_dir=args.benchmarks_dir,
        site_data=args.site_data,
        output_dir=(args.output_dir / "tiers") if args.output_dir else None,
        mock=args.mock,
        dry_run=False,
    )


def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    return args.model_dir / REPORT_SUBDIR


def build(
    args: argparse.Namespace,
    runner=subprocess.run,
    *,
    predictor_for=None,
) -> dict:
    """Run both halves and return one report with explicit labels intact."""
    parity = rep.build(parity_args(args), predictor_for=predictor_for)
    tiers = rsb.build(benchmark_args(args), runner)
    return {
        "schema_version": 1,
        "generated_by": "scripts/run_parity_and_tier_bench.py",
        "generated_at": em.utc_timestamp(),
        "mock": bool(args.mock),
        "tasks": rep.selected_tasks(args),
        "variants": rep.selected_variants(args),
        "model_dir": str(args.model_dir),
        "ollama_dir": str(args.ollama_dir),
        "benchmarks_dir": str(args.benchmarks_dir),
        "parity": parity,
        "tiers": tiers,
        "ok": parity["ok"] and tiers["ok"],
    }


def plan(args: argparse.Namespace) -> list[str]:
    """Both halves' resolved plans, with one shared dry-run header."""
    parity = rep.plan(parity_args(args))
    tiers = rsb.plan(benchmark_args(args))
    return [
        "[dry-run] no model calls, no files written",
        "== parity evaluation ==",
        *parity[1:],
        "== tier benchmarks ==",
        *tiers[1:],
    ]


def markdown(report: dict) -> str:
    lines = [
        "# Weightless parity and tier benchmark",
        "",
        f"- Tasks: {', '.join(report['tasks'])}",
        f"- Variants: {', '.join(report['variants'])}",
        f"- Mode: {'mock' if report['mock'] else 'local'}",
        f"- Result: {'PASS' if report['ok'] else 'FAIL'}",
        "",
        "## Tier benchmark release",
        "",
        "| Stage | OK | Detail |",
        "| --- | --- | --- |",
    ]
    for name, entry in report["tiers"]["stages"].items():
        lines.append(
            f"| {name} | {entry.get('ok')} | {rsb.stage_detail(name, entry)} |"
        )
    lines.extend(["", "## Parity evaluation", "", rep.markdown(report["parity"])])
    return "\n".join(lines)


def write_report(
    report: dict,
    output_dir: Path,
    now: datetime | None = None,
    *,
    prefix: str = REPORT_PREFIX,
) -> tuple[Path, Path]:
    json_path, md_path = em.timestamped_report_paths(output_dir, prefix, now)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(markdown(report), encoding="utf-8")
    return json_path, md_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run parity evaluation and hardware-tier benchmarks together.",
        epilog="Exit code: 1 when either half reports a failure, 2 on invalid input.",
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument(
        "--variants",
        "--quants",
        dest="variants",
        default=",".join(VARIANTS),
        help="comma-separated quant variants (--quants is an alias)",
    )
    parser.add_argument("--tiers", default=",".join(TIERS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ollama-dir", type=Path, default=DEFAULT_OLLAMA_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--golden-dir", type=Path, default=DEFAULT_GOLDEN_DIR)
    parser.add_argument("--test-data-dir", type=Path)
    parser.add_argument("--candidate", action="append", default=[], metavar="VARIANT=MODEL")
    parser.add_argument("--endpoint", default=em.DEFAULT_ENDPOINT)
    parser.add_argument("--seed", type=int, default=em.DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fail-on-regression", action="store_true")
    return parser


def run(
    argv: list[str] | None = None,
    runner=subprocess.run,
    *,
    predictor_for=None,
    prefix: str = REPORT_PREFIX,
) -> int:
    """The CLI body; sibling entry points reuse it with their own report prefix."""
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
    for name, entry in report["tiers"]["stages"].items():
        marker = "PASS" if entry.get("ok") else "FAIL"
        print(f"{marker}  tier:{name:<9} {rsb.stage_detail(name, entry)}")
    output_dir = resolve_output_dir(args)
    json_path, md_path = write_report(report, output_dir, prefix=prefix)
    print(f"reports: {json_path}, {md_path}")
    return 0 if report["ok"] else 1


def main(
    argv: list[str] | None = None,
    runner=subprocess.run,
    *,
    predictor_for=None,
) -> int:
    return run(argv, runner, predictor_for=predictor_for)


if __name__ == "__main__":
    raise SystemExit(main())
