#!/usr/bin/env python3
"""Quant honesty gate v3: metadata reproducibility plus the v2 invariants.

Sections:

* artifacts - per task/quant GGUF status (verified with SHA-256, or an
              explicit ``unmeasured`` label).
* gates     - per-task deterministic gate after think stripping.
* metadata  - every measured report must be reproducible: a timestamp, the
              model path, non-empty system metadata, and an explicit
              ``all_tiers_pass`` that agrees with its tier ``passed`` flags.
              A report missing any of these is a problem, not a guess.
* records   - the v2 record invariants: derived human sizes match their bytes,
              ``passed`` agrees with gates, rates in [0, 1], p95 >= mean,
              counts <= total, no numbers on unmeasured rows.

Usage:
    python scripts/gate_quant_honesty_v3.py --dry-run
    python scripts/gate_quant_honesty_v3.py --mock
    python scripts/gate_quant_honesty_v3.py --quants Q4_K_M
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

from scripts.gate_quant_honesty_v2 import record_problems_v2
from scripts.sync_quant_audit import guardrail_rows
from scripts.verify_release_parity import check_artifacts
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-honesty-v3")
REPORT_NAME = "gate-quant-honesty-v3.json"

MOCK_REPORTS: list[tuple[str, dict]] = [
    (
        "mock-measured.json",
        {
            "generated_at": "2026-12-09T00:00:00Z",
            "mock": False,
            "model_path": "mock://student-q4_k_m.gguf",
            "system": {"cpu": "mock", "ram_bytes": 1024},
            "all_tiers_pass": True,
            "tiers": [
                {
                    "tier": "tier0_local_rig",
                    "passed": True,
                    "gates": {"latency": True},
                    "p95_latency_ms": 10.0,
                    "mean_latency_ms": 5.0,
                    "tokens_per_second": 1.0,
                }
            ],
        },
    ),
    (
        "mock-labelled.json",
        {"mock": True, "model_path": "mock://student-q8_0.gguf", "tiers": [{"tier": "tier0_local_rig"}]},
    ),
]


def metadata_problems(name: str, payload: dict) -> list[str]:
    """A measured report must be reproducible and internally consistent."""
    problems: list[str] = []
    for field in ("generated_at", "model_path"):
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{name}: missing {field}")
    system = payload.get("system")
    if not isinstance(system, dict) or not system:
        problems.append(f"{name}: missing system metadata (unreproducible)")
    flag = payload.get("all_tiers_pass")
    tier_passed = [
        row.get("passed")
        for row in payload.get("tiers") or []
        if isinstance(row, dict)
    ]
    known = [value for value in tier_passed if isinstance(value, bool)]
    if not isinstance(flag, bool):
        problems.append(f"{name}: missing explicit all_tiers_pass")
    elif known and flag != all(known):
        problems.append(f"{name}: all_tiers_pass={flag} but its tiers say {all(known)}")
    return problems


def measured_reports(benchmarks_dir: Path) -> list[tuple[str, dict]]:
    reports: list[tuple[str, dict]] = []
    if not benchmarks_dir.is_dir():
        return reports
    for path in sorted(benchmarks_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and "tiers" in payload:
            reports.append((path.name, payload))
    return reports


def audit_metadata(benchmarks_dir: Path, *, mock: bool) -> dict:
    if mock:
        records = list(MOCK_REPORTS)
    else:
        records = measured_reports(benchmarks_dir)
    findings = []
    for name, payload in records:
        if payload.get("mock") is not False:
            continue  # mock reports are labelled and never claimed as measurements
        problems = metadata_problems(name, payload)
        findings.append({"report": name, "problems": problems})
    problems = [problem for finding in findings for problem in finding["problems"]]
    return {
        "measured_reports": len(findings),
        "clean": sum(1 for finding in findings if not finding["problems"]),
        "findings": findings,
        "problems": problems,
        "ok": not problems,
    }


def audit_records(benchmarks_dir: Path, *, mock: bool) -> dict:
    if mock:
        records = list(MOCK_REPORTS)
    else:
        records = measured_reports(benchmarks_dir)
    findings = [
        {"report": name, "problems": record_problems_v2(name, payload)}
        for name, payload in records
    ]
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
    metadata = audit_metadata(benchmarks_dir, mock=mock)
    records = audit_records(benchmarks_dir, mock=mock)
    ok = artifacts["ok"] and all(e["ok"] for e in gates.values()) and metadata["ok"] and records["ok"]
    return {
        "schema_version": 3,
        "generated_by": "scripts/gate_quant_honesty_v3.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "metadata": metadata,
        "records": records,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "tasks_ok": sum(1 for entry in gates.values() if entry["ok"]),
            "tasks_total": len(gates),
            "measured_reports": metadata["measured_reports"],
            "metadata_problems": len(metadata["problems"]),
            "record_problems": len(records["problems"]),
        },
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quant honesty gate v3: metadata reproducibility and record invariants."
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
    metadata, records = gate["metadata"], gate["records"]
    print(
        f"metadata     {metadata['clean']}/{metadata['measured_reports']} measured "
        f"report(s) reproducible, {len(metadata['problems'])} problem(s)"
    )
    for problem in metadata["problems"][:8]:
        print(f"UNREPRODUCIBLE {problem}")
    print(
        f"records      {records['clean']}/{records['reports']} report(s) clean, "
        f"{len(records['problems'])} finding(s)"
    )
    for problem in records["problems"][:8]:
        print(f"INCONSISTENT {problem}")
    summary = gate["summary"]
    print(
        f"honesty v3: {summary['artifacts_verified']}/{summary['artifacts_total']} artifacts "
        f"verified, {summary['tasks_ok']}/{summary['tasks_total']} gates ok, "
        f"{summary['measured_reports']} measured report(s), "
        f"{summary['metadata_problems']} metadata problem(s), "
        f"{summary['record_problems']} record problem(s)"
    )
    print("honesty v3 passed" if gate["ok"] else "honesty v3 FAILED")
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
