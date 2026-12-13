#!/usr/bin/env python3
"""Release the benchmark results to the site, end to end.

Stages:

* paths    - --model-dir must route to D: (--mock labels a C: path as a test
             allowance, matching the storage policy).
* bench    - scripts/bench_targets.py once per hardware tier, writing reports
             into --benchmarks-dir. Not run in --mock: labelled unmeasured,
             with the exact commands listed.
* profile  - scripts/profile_quants.py for the requested quants into
             --benchmarks-dir. Not run in --mock (same labelling).
* matrix   - every tier x quant cell from the newest MEASURED report, or an
             explicit "unmeasured/pending" label. Numbers are never invented.
* manifest - scripts/build_release_manifest.py metadata checksums with weights
             and GGUFs EXCLUDED (hash_weights=False), then audited to prove no
             weight file was hashed and at least one is listed as excluded.
* site     - scripts/sync_site.py publishes --site-data from explicit
             benchmark/eval sources (a bare call would write a sample payload),
             then scripts/sync_site.py --check validates the committed payload.
* pytest   - python -m pytest (labelled, never nested, in --mock).
* quality  - scripts/check_quality.py --skip-tests.
* honesty  - reports and the site payload keep explicit mock/measured labels
             and unmeasured rows carry no numbers.
* git      - no weight file is tracked or staged.

Reports go to <output-dir> (default <model-dir>/reports/release-site-benchmarks).
Heavy artifacts stay on D:; --mock never writes benchmark reports.

Usage:
    python scripts/release_site_benchmarks.py --dry-run
    python scripts/release_site_benchmarks.py --mock
    python scripts/release_site_benchmarks.py --quants q4_k_m,q8_0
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
from scripts.build_release_manifest import build_manifest, write_manifest
from scripts.check_push_readiness import check_git
from scripts.gate_golden_and_site import placeholder_section
from scripts.run_live_quant_build import drive_problems
from scripts.sync_quant_site_results import publish_sources, results_matrix
from weightless.task_schema import load_targets_config

QUANTS = ("q4_k_m", "q8_0")
CANONICAL = {"q4_k_m": "Q4_K_M", "q8_0": "Q8_0"}
# One source of truth: the tier names and their order come from the config.
TIERS = tuple(load_targets_config().tiers)
SCRIPTS_DIR = REPO_ROOT / "scripts"
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.js"
REPORT_NAME = "release-site-benchmarks.json"
FIXTURE_RELEASE_MANIFEST: dict = {
    "checksums": [{"path": "config.json", "sha256": "a" * 64, "bytes": 2}],
    "excluded_files": [{"path": "model.gguf", "reason": "GGUF weights"}],
    "weights": [],
}


def split_csv(value: str, allowed: tuple[str, ...], label: str) -> list[str]:
    """Normalize a comma-separated argparse value and reject unknown names."""
    names = [item.strip().casefold() for item in value.split(",") if item.strip()]
    if not names:
        raise ValueError(f"no {label} selected")
    unknown = [name for name in names if name not in allowed]
    if unknown:
        raise ValueError(f"unknown {label}: {unknown}; expected one of {list(allowed)}")
    return names


def normalize(args: argparse.Namespace) -> argparse.Namespace:
    """Turn raw argparse strings into validated lists (idempotent)."""
    if not isinstance(args.quants, list):
        args.quants = split_csv(args.quants, QUANTS, "quant")
    if not isinstance(args.tiers, list):
        args.tiers = split_csv(args.tiers, TIERS, "tier")
    return args


def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    return args.model_dir / "reports" / "release-site-benchmarks"


def paths_stage(args: argparse.Namespace) -> dict:
    """The model dir must be on D:; --mock labels C: allowances for tests."""
    problems = drive_problems(args.model_dir)
    labels: list[dict] = []
    if problems and args.mock:
        labels.append(
            {
                "row": "model_dir",
                "label": f"mock: C: path allowed for tests ({args.model_dir})",
            }
        )
        problems = []
    return {
        "ok": not problems,
        "model_dir": str(args.model_dir),
        "problems": problems,
        "labels": labels,
    }


def bench_commands(args: argparse.Namespace) -> list[list[str]]:
    """One bench_targets.py run per tier, all into the benchmarks dir."""
    golden = GOLDEN_DIR / "cli_helper.jsonl"
    return [
        [
            sys.executable,
            str(SCRIPTS_DIR / "bench_targets.py"),
            "--test-data",
            str(golden),
            "--target-group",
            tier,
            "--report-dir",
            str(args.benchmarks_dir),
        ]
        for tier in args.tiers
    ]


def profile_commands(args: argparse.Namespace) -> list[list[str]]:
    """One profile_quants.py run covering every requested quant."""
    return [
        [
            sys.executable,
            str(SCRIPTS_DIR / "profile_quants.py"),
            "--quant",
            ",".join(CANONICAL[quant] for quant in args.quants),
            "--model-dir",
            str(args.model_dir),
            "--report-dir",
            str(args.benchmarks_dir),
        ]
    ]


def command_stage(name: str, commands: list[list[str]], runner, *, mock: bool) -> dict:
    """Run the heavy commands, or label them unmeasured in mock mode."""
    if mock:
        return {
            "ok": True,
            "mock": True,
            "label": f"unmeasured: {name} not run in mock mode",
            "commands": commands,
            "rows": [],
        }
    rows: list[dict] = []
    problems: list[str] = []
    for command in commands:
        try:
            completed = runner(command, cwd=REPO_ROOT, check=False)
            exit_code = completed.returncode
        except (OSError, subprocess.SubprocessError) as exc:
            rows.append(
                {
                    "exit": None,
                    "command": command,
                    "label": f"unmeasured: could not run ({exc})",
                }
            )
            problems.append(str(exc))
            continue
        rows.append({"exit": exit_code, "command": command})
        if exit_code != 0:
            problems.append(f"{Path(command[1]).name} exited {exit_code}")
    return {"ok": not problems, "mock": False, "rows": rows, "problems": problems}


def bench_stage(args: argparse.Namespace, runner) -> dict:
    return command_stage("bench", bench_commands(args), runner, mock=args.mock)


def profile_stage(args: argparse.Namespace, runner) -> dict:
    return command_stage("profile", profile_commands(args), runner, mock=args.mock)


def matrix_stage(args: argparse.Namespace) -> dict:
    """Measured tier x quant cells, or explicit pending labels (never mock)."""
    return results_matrix(args.benchmarks_dir, args.tiers, args.quants, mock=False)


def manifest_stage(args: argparse.Namespace) -> dict:
    """Release metadata checksums with weights excluded, then audited."""
    if args.mock:
        result = audit_manifest(FIXTURE_RELEASE_MANIFEST, None)
        return {
            "ok": result["ok"],
            "mock": True,
            "label": "mock: fixture manifest audited, weights excluded",
            "weights_hashed": len(FIXTURE_RELEASE_MANIFEST.get("weights") or []),
            "excluded_weights": len(FIXTURE_RELEASE_MANIFEST.get("excluded_files") or []),
            "problems": result.get("problems", []),
        }
    artifact_dir = args.model_dir / "artifacts" / "student-multi-v6"
    if not artifact_dir.is_dir():
        artifact_dir = args.model_dir / "artifacts"
    out_path = resolve_output_dir(args) / "release-manifest.json"
    try:
        manifest = build_manifest(
            artifact_dir,
            task_configs=[TASKS_DIR / f"{task}.yaml" for task in ("cli_helper", "json_formatter", "regex_builder")],
            out_path=out_path,
            benchmark_dir=args.benchmarks_dir,
            hash_weights=False,
        )
    except (OSError, ValueError) as exc:
        return {
            "ok": False,
            "mock": False,
            "artifact_dir": str(artifact_dir),
            "problems": [str(exc)],
        }
    write_manifest(manifest, out_path)
    result = audit_manifest(manifest, None)
    return {
        "ok": result["ok"],
        "mock": False,
        "artifact_dir": str(artifact_dir),
        "manifest": str(out_path),
        "weights_hashed": len(manifest.get("weights") or []),
        "excluded_weights": len(manifest.get("excluded_files") or []),
        "problems": result.get("problems", []),
    }


def site_stage(args: argparse.Namespace, runner) -> dict:
    """Publish from explicit sources (real runs only), then check them.

    The check reuses the same sources so it proves the committed payload equals
    a fresh rebuild, not merely that the payload parses.
    """
    commands: list[tuple[str, list[str]]] = []
    publish_label = None
    sources: dict = {"benchmark": None, "eval": None}
    if not args.mock:
        sources = publish_sources(args.benchmarks_dir, args.quants)
        if sources["benchmark"] or sources["eval"]:
            publish = [sys.executable, str(SCRIPTS_DIR / "sync_site.py")]
            if sources["benchmark"]:
                publish += ["--benchmark", sources["benchmark"]]
            if sources["eval"]:
                publish += ["--eval", sources["eval"]]
            publish += ["--out-dir", str(args.site_data.parent)]
            commands.append(("publish", publish))
        else:
            publish_label = "unmeasured: no reports available to publish"
    check = [
        sys.executable,
        str(SCRIPTS_DIR / "sync_site.py"),
        "--check",
        "--out-dir",
        str(args.site_data.parent),
    ]
    for flag, key in (("--benchmark", "benchmark"), ("--eval", "eval")):
        if sources.get(key):
            check += [flag, sources[key]]
    commands.append(("check", check))
    rows: list[dict] = []
    problems: list[str] = []
    for name, command in commands:
        try:
            completed = runner(command, cwd=REPO_ROOT, check=False)
            exit_code = completed.returncode
        except (OSError, subprocess.SubprocessError) as exc:
            rows.append(
                {"step": name, "exit": None, "label": f"unmeasured: could not run ({exc})"}
            )
            problems.append(str(exc))
            continue
        rows.append({"step": name, "exit": exit_code})
        if exit_code != 0:
            problems.append(f"{name}: exit {exit_code}")
    return {
        "ok": not problems,
        "rows": rows,
        "problems": problems,
        "publish_label": publish_label,
    }


def pytest_stage(runner, *, mock: bool) -> dict:
    """The full suite; never nested inside a mock run of this script."""
    if mock:
        return {"ok": True, "label": "unmeasured: pytest not nested in mock mode"}
    command = [sys.executable, "-m", "pytest"]
    try:
        completed = runner(command, cwd=REPO_ROOT, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "problem": str(exc), "command": command}
    return {"ok": completed.returncode == 0, "exit": completed.returncode, "command": command}


def quality_stage(runner) -> dict:
    """The pytest half is a separate stage, so run the quality gate without it."""
    command = [sys.executable, str(SCRIPTS_DIR / "check_quality.py"), "--skip-tests"]
    try:
        completed = runner(command, cwd=REPO_ROOT, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "problem": str(exc), "command": command}
    return {"ok": completed.returncode == 0, "exit": completed.returncode, "command": command}


def git_stage(args: argparse.Namespace) -> dict:
    """No weight file may be tracked or staged; committing stays with the operator."""
    if args.mock:
        return {"ok": True, "skipped": "mock", "files": []}
    return check_git(REPO_ROOT)


def build(args: argparse.Namespace, runner=subprocess.run) -> dict:
    """Run every stage and return the serializable report."""
    normalize(args)
    stages = {
        "paths": paths_stage(args),
        "bench": bench_stage(args, runner),
        "profile": profile_stage(args, runner),
        "matrix": matrix_stage(args),
        "manifest": manifest_stage(args),
        "site": site_stage(args, runner),
        "pytest": pytest_stage(runner, mock=args.mock),
        "quality": quality_stage(runner),
        "honesty": placeholder_section(args.benchmarks_dir, args.site_data, mock=args.mock),
        "git": git_stage(args),
    }
    return {
        "schema_version": 1,
        "generated_by": "scripts/release_site_benchmarks.py",
        "mock": args.mock,
        "quants": args.quants,
        "tiers": args.tiers,
        "model_dir": str(args.model_dir),
        "benchmarks_dir": str(args.benchmarks_dir),
        "site_data": str(args.site_data),
        "stages": stages,
        "ok": all(entry.get("ok") for entry in stages.values()),
    }


def plan(args: argparse.Namespace) -> list[str]:
    """Resolved dry-run plan; validates the quant and tier names."""
    normalize(args)
    lines = [
        "[dry-run] no model calls, no files written",
        f"paths: model_dir={args.model_dir} (D: required unless --mock)",
        f"bench: {len(args.tiers)} tiers via bench_targets.py -> {args.benchmarks_dir}",
        f"profile: {args.quants} via profile_quants.py -> {args.benchmarks_dir}",
        f"matrix: {len(args.tiers) * len(args.quants)} tier x quant cells (measured or pending)",
        "manifest: release metadata checksums, weights/GGUFs excluded",
        f"site: publish {args.site_data} from explicit sources, then sync_site --check",
        "pytest: python -m pytest",
        "quality: check_quality.py --skip-tests",
        "git: no tracked weight files",
    ]
    return lines


def stage_detail(name: str, entry: dict) -> str:
    if name in {"bench", "profile"}:
        return entry.get("label") or ", ".join(
            f"exit={row['exit']}" for row in entry.get("rows") or []
        )
    if name == "matrix":
        return f"{entry['measured']} measured, {entry['pending']} pending"
    if name == "manifest":
        return (
            entry.get("manifest")
            or entry.get("label")
            or "; ".join(entry.get("problems") or [])
        )
    if name == "site":
        return ", ".join(f"{row['step']}={row['exit']}" for row in entry["rows"])
    if name == "pytest":
        return entry.get("label") or f"exit={entry.get('exit')}"
    if name == "quality":
        return f"exit={entry.get('exit')}" if "exit" in entry else str(entry.get("problem"))
    if name == "honesty":
        return f"{entry['payloads']} payload(s), {len(entry['problems'])} problem(s)"
    if name == "paths":
        return "; ".join(entry["problems"]) or "routed to D:"
    if name == "git":
        return entry.get("skipped") or f"{len(entry.get('files') or [])} tracked weight file(s)"
    return "ok"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark tiers and quants, then release the results to the site.",
        epilog="Exit code: 0 when every stage passes, 1 otherwise.",
    )
    parser.add_argument(
        "--quants", default=",".join(QUANTS), help="comma-separated quant variants"
    )
    parser.add_argument(
        "--tiers", default=",".join(TIERS), help="comma-separated hardware tiers"
    )
    parser.add_argument(
        "--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="artifact root on D:"
    )
    parser.add_argument(
        "--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR,
        help="report directory (default: artifacts/benchmarks)",
    )
    parser.add_argument(
        "--site-data", type=Path, default=DEFAULT_SITE_DATA,
        help="site payload (default: docs/data/benchmarks.js)",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="report directory (default: <model-dir>/reports/release-site-benchmarks)",
    )
    parser.add_argument("--mock", action="store_true", help="offline: no model calls, no publish")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def run(
    argv: list[str] | None = None,
    runner=subprocess.run,
    *,
    report_name: str = REPORT_NAME,
) -> int:
    """The CLI body; sibling entry points reuse it with their own report name."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.dry_run:
            for line in plan(args):
                print(line)
            return 0
        report = build(args, runner)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for name, entry in report["stages"].items():
        marker = "PASS" if entry.get("ok") else "FAIL"
        print(f"{marker}  {name:<9} {stage_detail(name, entry)}")
    matrix = report["stages"]["matrix"]
    for key in matrix["pending_cells"][:6]:
        print(f"  pending {key}: {matrix['cells'][key]['label']}")
    out_dir = resolve_output_dir(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / report_name
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    print("site benchmarks released" if report["ok"] else "site benchmark release FAILED")
    return 0 if report["ok"] else 1


def main(argv: list[str] | None = None, runner=subprocess.run) -> int:
    return run(argv, runner)


if __name__ == "__main__":
    raise SystemExit(main())
