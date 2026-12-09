#!/usr/bin/env python3
"""Audit artifact, task-check and benchmark honesty end to end.

Sections:

* artifacts   - every requested Q8_0/Q4_K_M GGUF resolves, is non-empty and
                gets a SHA-256; missing or mocked rows stay explicitly
                labelled ``unmeasured``.
* gates       - the deterministic gatekeeper per task after think stripping
                (mkdir allow-list, safe CLI, strict JSON, valid regex).
* coverage    - each task must have claimed explorer examples and all of
                them must pass their gate.
* benchmarks  - every report is audited: an explicit mock/measured label,
                no numbers on unmeasured rows and no row claiming a pass
                without its latency/throughput/RSS evidence. Legacy reports
                without a label are warnings, not failures.

A final honesty score is the fraction of these checks that passed.

Usage:
    python scripts/audit_quant_honesty.py --dry-run
    python scripts/audit_quant_honesty.py --mock
    python scripts/audit_quant_honesty.py --quants Q4_K_M --tasks cli_helper
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.sync_quant_audit import guardrail_rows
from scripts.verify_release_parity import (
    DEFAULT_BENCHMARKS_DIR,
    DEFAULT_MODEL_DIR,
    DEFAULT_TASK_EXAMPLES,
    MOCK_TASK_EXAMPLES,
    TASKS,
    check_artifacts,
    check_task_outputs,
    load_task_examples,
)
from weightless.router import QUANTS

DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-honesty")
REPORT_NAME = "quant-honesty.json"
MEASUREMENT_FIELDS = (
    "artifact_bytes",
    "peak_rss_bytes",
    "p95_latency_ms",
    "tokens_per_second",
    "verifier_pass_rate",
)
EVIDENCE_FIELDS = ("p95_latency_ms", "tokens_per_second", "peak_rss_bytes")

MOCK_REPORTS: list[tuple[str, dict]] = [
    (
        "mock-measured.json",
        {
            "mock": False,
            "model_path": "student-q4_k_m.gguf",
            "tiers": [
                {
                    "tier": "tier0_local_rig",
                    "passed": True,
                    "p95_latency_ms": 776.5,
                    "tokens_per_second": 58.6,
                    "peak_rss_bytes": 206 * 1024**2,
                }
            ],
        },
    ),
    (
        "mock-labelled.json",
        {
            "mock": True,
            "model_path": "student-q8_0.gguf",
            "tiers": [{"tier": "tier0_local_rig", "p95_latency_ms": 1.0, "tokens_per_second": 1.0}],
        },
    ),
]


def audit_report(name: str, payload: dict) -> dict:
    """Honesty findings for one benchmark report."""
    problems: list[str] = []
    warnings: list[str] = []
    label = payload.get("mock")
    if not isinstance(label, bool):
        warnings.append("missing explicit mock/measured label")
    for row in (payload.get("tiers") or []) + (payload.get("candidates") or []):
        label_name = row.get("tier") or row.get("name") or "unnamed"
        if row.get("measured") is False:
            for field in MEASUREMENT_FIELDS:
                if row.get(field) is not None:
                    problems.append(f"{label_name}: unmeasured but has {field}")
        if row.get("passed") is True and label is False:
            absent = [field for field in EVIDENCE_FIELDS if row.get(field) is None]
            if absent:
                problems.append(f"{label_name}: claims pass without {absent}")
    return {
        "report": name,
        "mock": label,
        "tiers": len(payload.get("tiers") or []),
        "problems": problems,
        "warnings": warnings,
        "honest": not problems,
    }


def audit_benchmarks(benchmarks_dir: Path, *, mock: bool) -> dict:
    """Audit every report; mock mode audits in-memory fixtures instead."""
    if mock:
        payloads = list(MOCK_REPORTS)
    else:
        payloads = []
        if benchmarks_dir.is_dir():
            for path in sorted(benchmarks_dir.rglob("*.json")):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8-sig"))
                except (OSError, ValueError):
                    continue
                if isinstance(payload, dict) and "tiers" in payload:
                    payloads.append((path.name, payload))
    reports = [audit_report(name, payload) for name, payload in payloads]
    problems = [
        f"{report['report']}: {problem}"
        for report in reports
        for problem in report["problems"]
    ]
    warnings = [
        f"{report['report']}: {warning}"
        for report in reports
        for warning in report["warnings"]
    ]
    return {
        "reports": reports,
        "total": len(reports),
        "honest": sum(1 for report in reports if report["honest"]),
        "problems": problems,
        "warnings": warnings,
        "ok": not problems,
    }


def task_coverage(examples: dict, tasks: list[str]) -> dict:
    """Every task needs claimed examples that all pass their gate."""
    result = check_task_outputs(examples, tasks)
    coverage = {}
    for task in tasks:
        claimed = [
            row
            for row in result["rows"]
            if row["task"] == task and "gate_passed" in row and not row.get("informational")
        ]
        failed = [row for row in claimed if not row["gate_passed"]]
        coverage[task] = {
            "claimed": len(claimed),
            "passed": len(claimed) - len(failed),
            "covered": bool(claimed) and not failed,
        }
    return {
        "tasks": coverage,
        "problems": result["problems"],
        "ok": all(entry["covered"] for entry in coverage.values()),
    }


def audit(args: argparse.Namespace) -> dict:
    artifacts = check_artifacts(args.model_dir, args.quants, args.tasks, mock=args.mock)
    gates = guardrail_rows(args.tasks)
    examples = (
        MOCK_TASK_EXAMPLES if args.mock else load_task_examples(args.task_examples)
    )
    coverage = task_coverage(examples, args.tasks)
    benchmarks = audit_benchmarks(args.benchmarks_dir, mock=args.mock)
    checks = {
        "artifacts": bool(artifacts["ok"]),
        **{f"gate:{task}": entry["ok"] for task, entry in gates.items()},
        **{f"coverage:{task}": entry["covered"] for task, entry in coverage["tasks"].items()},
        "benchmarks": benchmarks["ok"],
    }
    passed = sum(1 for value in checks.values() if value)
    return {
        "schema_version": 1,
        "generated_by": "scripts/audit_quant_honesty.py",
        "mock": args.mock,
        "quants": args.quants,
        "tasks": args.tasks,
        "artifacts": artifacts,
        "gates": gates,
        "coverage": coverage,
        "benchmarks": benchmarks,
        "honesty": {
            "checks": len(checks),
            "passed": passed,
            "score": round(passed / len(checks), 3) if checks else 0.0,
            "failed": sorted(name for name, value in checks.items() if not value),
        },
        "ok": passed == len(checks),
    }


def describe_plan(args: argparse.Namespace) -> list[str]:
    return [
        f"artifacts: {','.join(args.quants)} for {','.join(args.tasks)} under {args.model_dir}"
        + (" [mock]" if args.mock else ""),
        f"gates: deterministic gate self-check for {','.join(args.tasks)}",
        f"coverage: claimed explorer examples in {args.task_examples}"
        + (" [mock]" if args.mock else ""),
        f"benchmarks: per-report honesty audit of {args.benchmarks_dir}"
        + (" [mock]" if args.mock else ""),
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit artifact, task-check and benchmark honesty."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--task-examples", type=Path, default=DEFAULT_TASK_EXAMPLES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    quants = [item.strip() for item in args.quants.split(",") if item.strip()]
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in quants if item not in QUANTS] + [
        item for item in tasks if item not in TASKS
    ]
    if unknown:
        parser.error(f"unknown quant or task: {unknown}")
    args.quants = quants
    args.tasks = tasks

    if args.dry_run:
        print("[dry-run] no checks run, no files written")
        for line in describe_plan(args):
            print(line)
        return 0

    summary = audit(args)
    artifacts = summary["artifacts"]
    verified = sum(
        1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
    )
    print(
        f"artifacts    {verified}/{len(artifacts['artifacts'])} verified"
        + (" [mock]" if artifacts["mock"] else "")
    )
    for task, entry in summary["gates"].items():
        print(f"gate:{task:<13} {entry['passed']}/{entry['cases']} cases behave")
    for task, entry in summary["coverage"]["tasks"].items():
        print(f"coverage:{task:<9} {entry['passed']}/{entry['claimed']} claimed examples pass")
    print(
        f"benchmarks   {summary['benchmarks']['honest']}/{summary['benchmarks']['total']} "
        f"report(s) honest, {len(summary['benchmarks']['warnings'])} warning(s)"
    )
    honesty = summary["honesty"]
    print(
        f"honesty score: {honesty['score']} ({honesty['passed']}/{honesty['checks']} checks)"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    print("honesty audit clean" if summary["ok"] else "honesty audit FAILED")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
