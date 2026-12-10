#!/usr/bin/env python3
"""Verify the honesty of every benchmark record and the release ledger.

Sections:

* artifacts  - each requested Q8_0/Q4_K_M GGUF resolves, is non-empty and
               gets a SHA-256; missing or mocked rows stay labelled
               ``unmeasured``.
* gates      - per-task deterministic gate after think stripping.
* records    - every benchmark report and candidate is internally
               consistent: an explicit mock/measured label, `passed`
               agreeing with its own `gates`, rates inside [0, 1],
               p95 >= mean latency, counts never exceeding their total,
               GGUF file lists summing to their recorded total, and no
               numbers on rows marked unmeasured.
* summary    - counts and one ok flag.

Usage:
    python scripts/verify_ledger_honesty.py --dry-run
    python scripts/verify_ledger_honesty.py --mock
    python scripts/verify_ledger_honesty.py --quants Q4_K_M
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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\ledger-honesty-verify")
REPORT_NAME = "verify-ledger-honesty.json"
RATE_FIELDS = (
    "format_valid_rate",
    "safety_compliance_rate",
    "verifier_pass_rate",
    "exact_match_rate",
    "structural_match_rate",
)
COUNT_FIELDS = ("verifier_pass", "format_valid", "safety_compliant", "exact_match")
MEASURE_FIELDS = (
    "artifact_bytes",
    "peak_rss_bytes",
    "p95_latency_ms",
    "mean_latency_ms",
    "tokens_per_second",
    "verifier_pass_rate",
)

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
                    "gates": {"latency": True, "accuracy": True},
                    "p95_latency_ms": 776.55,
                    "mean_latency_ms": 500.0,
                    "tokens_per_second": 58.6,
                    "peak_rss_bytes": 206 * 1024**2,
                    "artifact_bytes": 397807584,
                    "format_valid_rate": 1.0,
                    "verifier_pass_rate": 0.9,
                    "verifier_pass": 9,
                    "total": 10,
                }
            ],
        },
    ),
    (
        "mock-labelled.json",
        {
            "mock": True,
            "model_path": "student-q8_0.gguf",
            "tiers": [{"tier": "tier0_local_rig", "p95_latency_ms": 1.0}],
        },
    ),
]


def row_problems(name: str, row: dict, kind: str) -> list[str]:
    """Internal-consistency invariants for one tier or candidate row."""
    problems: list[str] = []
    label = row.get("tier") or row.get("name") or kind
    if row.get("measured") is False or row.get("peak_rss_measured") is False:
        for field in MEASURE_FIELDS:
            if row.get(field) is not None:
                problems.append(f"{name}: {label} unmeasured but has {field}")
    gates = row.get("gates")
    if isinstance(gates, dict) and isinstance(row.get("passed"), bool):
        expected = all(bool(value) for value in gates.values())
        if row["passed"] != expected:
            problems.append(
                f"{name}: {label} passed={row['passed']} but its gates say {expected}"
            )
    for field in RATE_FIELDS:
        value = row.get(field)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            problems.append(f"{name}: {label} {field}={value!r} is not a rate in [0, 1]")
    p95, mean = row.get("p95_latency_ms"), row.get("mean_latency_ms")
    if isinstance(p95, (int, float)) and isinstance(mean, (int, float)) and p95 < mean:
        problems.append(f"{name}: {label} p95={p95} is below mean={mean}")
    total = row.get("total")
    if isinstance(total, int):
        for field in COUNT_FIELDS:
            value = row.get(field)
            if isinstance(value, int) and value > total:
                problems.append(f"{name}: {label} {field}={value} exceeds total={total}")
    files = row.get("gguf_files")
    sizes = (
        [item.get("bytes") for item in files if isinstance(item, dict)]
        if isinstance(files, list)
        else []
    )
    recorded_total = row.get("gguf_total_bytes")
    if (
        sizes
        and all(isinstance(size, int) for size in sizes)
        and isinstance(recorded_total, int)
    ):
        total = sum(size for size in sizes if isinstance(size, int))
        if total != recorded_total:
            problems.append(
                f"{name}: {label} gguf files sum to {total} but total is {recorded_total}"
            )
    return problems


def record_problems(name: str, payload: dict) -> list[str]:
    problems: list[str] = []
    for kind in ("tiers", "candidates"):
        for row in payload.get(kind) or []:
            if isinstance(row, dict):
                problems.extend(row_problems(name, row, kind.rstrip("s")))
    return problems


def record_warnings(name: str, payload: dict) -> list[str]:
    """Legacy reports predate the explicit label, so it is a warning."""
    if isinstance(payload.get("mock"), bool):
        return []
    return [f"{name}: missing explicit mock/measured label"]


def audit_records(benchmarks_dir: Path, *, mock: bool) -> dict:
    """Per-report findings, mock fixtures or every JSON report on disk."""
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
                if isinstance(payload, dict) and (
                    "tiers" in payload or "candidates" in payload
                ):
                    records.append((path.name, payload))
    reports = [
        {
            "report": name,
            "problems": record_problems(name, payload),
            "warnings": record_warnings(name, payload),
        }
        for name, payload in records
    ]
    problems = [problem for report in reports for problem in report["problems"]]
    warnings = [warning for report in reports for warning in report["warnings"]]
    return {
        "reports": len(reports),
        "clean": sum(1 for report in reports if not report["problems"]),
        "findings": reports,
        "problems": problems,
        "warnings": warnings,
        "ok": not problems,
    }


def build_report(
    model_dir: Path, benchmarks_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    gates = guardrail_rows(tasks)
    records = audit_records(benchmarks_dir, mock=mock)
    ok = (
        artifacts["ok"]
        and all(entry["ok"] for entry in gates.values())
        and records["ok"]
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/verify_ledger_honesty.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "records": records,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "tasks_ok": sum(1 for entry in gates.values() if entry["ok"]),
            "tasks_total": len(gates),
            "reports": records["reports"],
            "record_problems": len(records["problems"]),
        },
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify benchmark-record and ledger honesty invariants."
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

    report = build_report(
        args.model_dir, args.benchmarks_dir, quants, tasks, mock=args.mock
    )
    records = report["records"]
    print(
        f"records      {records['clean']}/{records['reports']} report(s) clean, "
        f"{len(records['problems'])} finding(s)"
    )
    for problem in records["problems"][:8]:
        print(f"INCONSISTENT {problem}")
    summary = report["summary"]
    print(
        f"ledger honesty: {summary['artifacts_verified']}/{summary['artifacts_total']} "
        f"artifacts verified, {summary['tasks_ok']}/{summary['tasks_total']} gates ok, "
        f"{summary['reports']} report(s), {summary['record_problems']} record problem(s)"
    )
    print("ledger honest" if report["ok"] else "ledger honesty FAILED")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
