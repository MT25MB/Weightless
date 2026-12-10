#!/usr/bin/env python3
"""Quant honesty gate v5: rate/count arithmetic consistency.

Sections:

* artifacts  - per task/quant GGUF status (verified with SHA-256, or an
               explicit ``unmeasured`` label).
* gates      - per-task deterministic gate after think stripping.
* arithmetic - whenever a report row carries both a rate and its count, the
               rate must equal count / total (rounded to three places):
               verifier_pass_rate, format_valid_rate, safety_compliance_rate
               and exact_match_rate. A rate that disagrees with its own
               counts is a fabricated-looking metric. A positive count with
               a non-positive total is a problem too; a rate without counts
               is simply not checked.

Usage:
    python scripts/gate_quant_honesty_v5.py --dry-run
    python scripts/gate_quant_honesty_v5.py --mock
    python scripts/gate_quant_honesty_v5.py --quants Q4_K_M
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
from scripts.verify_release_parity import check_artifacts
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-honesty-v5")
REPORT_NAME = "gate-quant-honesty-v5.json"
RATE_COUNT_PAIRS = (
    ("verifier_pass_rate", "verifier_pass"),
    ("format_valid_rate", "format_valid"),
    ("safety_compliance_rate", "safety_compliant"),
    ("exact_match_rate", "exact_match"),
)
TOLERANCE = 0.001

MOCK_REPORTS: list[tuple[str, dict]] = [
    (
        "mock-measured.json",
        {
            "mock": False,
            "model_path": "mock://student-q4_k_m.gguf",
            "tiers": [
                {
                    "tier": "tier0_local_rig",
                    "total": 10,
                    "verifier_pass": 9,
                    "verifier_pass_rate": 0.9,
                    "format_valid": 10,
                    "format_valid_rate": 1.0,
                }
            ],
        },
    ),
]


def arithmetic_problems(name: str, row: dict, kind: str) -> list[str]:
    """Rates must agree with their counts and total."""
    problems: list[str] = []
    label = row.get("tier") or row.get("name") or kind
    total = row.get("total")
    has_counts = any(row.get(count) is not None for _, count in RATE_COUNT_PAIRS)
    if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
        if has_counts:
            problems.append(f"{name}: {label} has counts but total={total!r}")
        return problems
    for rate_field, count_field in RATE_COUNT_PAIRS:
        rate, count = row.get(rate_field), row.get(count_field)
        if rate is None or count is None:
            continue
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or isinstance(count, bool) or not isinstance(count, int):
            problems.append(f"{name}: {label} {rate_field}/{count_field} are not numbers")
            continue
        expected = round(count / total, 3)
        if abs(float(rate) - expected) > TOLERANCE:
            problems.append(
                f"{name}: {label} {rate_field}={rate} but {count_field}/{total}={expected}"
            )
    return problems


def arithmetic_audit(benchmarks_dir: Path, *, mock: bool) -> dict:
    if mock:
        records = list(MOCK_REPORTS)
    else:
        records = []
        if benchmarks_dir.is_dir():
            for path in sorted(benchmarks_dir.rglob("*.json")):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8-sig"))
                except (OSError, ValueError):
                    continue
                if isinstance(payload, dict) and payload.get("mock") is False:
                    records.append((path.name, payload))
    findings = []
    for name, payload in records:
        problems: list[str] = []
        for kind in ("tiers", "candidates"):
            for row in payload.get(kind) or []:
                if isinstance(row, dict):
                    problems.extend(arithmetic_problems(name, row, kind.rstrip("s")))
        findings.append({"report": name, "problems": problems})
    problems = [problem for finding in findings for problem in finding["problems"]]
    return {
        "reports": len(findings),
        "clean": sum(1 for finding in findings if not finding["problems"]),
        "findings": findings,
        "problems": problems,
        "ok": not problems,
    }


def build_gate(
    model_dir: Path, benchmarks_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    gates = guardrail_rows(tasks)
    arithmetic = arithmetic_audit(benchmarks_dir, mock=mock)
    ok = artifacts["ok"] and all(entry["ok"] for entry in gates.values()) and arithmetic["ok"]
    return {
        "schema_version": 5,
        "generated_by": "scripts/gate_quant_honesty_v5.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "arithmetic": arithmetic,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "tasks_ok": sum(1 for entry in gates.values() if entry["ok"]),
            "tasks_total": len(gates),
            "reports": arithmetic["reports"],
            "arithmetic_problems": len(arithmetic["problems"]),
        },
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quant honesty gate v5: rate/count arithmetic consistency."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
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

    gate = build_gate(
        args.model_dir, args.benchmarks_dir, quants, tasks, mock=args.mock
    )
    arithmetic = gate["arithmetic"]
    print(
        f"arithmetic   {arithmetic['clean']}/{arithmetic['reports']} report(s) consistent, "
        f"{len(arithmetic['problems'])} problem(s)"
    )
    for problem in arithmetic["problems"][:8]:
        print(f"INCONSISTENT {problem}")
    summary = gate["summary"]
    print(
        f"honesty v5: {summary['artifacts_verified']}/{summary['artifacts_total']} artifacts "
        f"verified, {summary['tasks_ok']}/{summary['tasks_total']} gates ok, "
        f"{summary['reports']} report(s), {summary['arithmetic_problems']} arithmetic problem(s)"
    )
    print("honesty v5 passed" if gate["ok"] else "honesty v5 FAILED")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if gate["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
