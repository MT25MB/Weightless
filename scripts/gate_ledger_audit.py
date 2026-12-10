#!/usr/bin/env python3
"""Audit the release ledger: artifacts, gates, coverage, provenance, labels.

Sections:

* artifacts  - each requested Q8_0/Q4_K_M GGUF resolves, is non-empty and
               gets a SHA-256; missing or mocked rows stay labelled
               ``unmeasured``.
* gates      - per-task deterministic gate after think stripping (mkdir
               allow-list, safe CLI, strict JSON, valid regex).
* coverage   - every task configured in configs/tasks/ is either audited or
               explicitly labelled as not audited, and no measured benchmark
               may exist for a quant without an artifact entry.
* provenance - every recorded artifact SHA-256 is recomputed from the file and
               every measured benchmark figure is re-read from its report;
               anything that does not reproduce is a problem.
* placeholders - reports keep explicit mock/measured labels and unmeasured
               rows never carry numbers.

Usage:
    python scripts/gate_ledger_audit.py --dry-run
    python scripts/gate_ledger_audit.py --mock
    python scripts/gate_ledger_audit.py --quants Q4_K_M
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.publish_bench_ledger import collect_benchmarks
from scripts.sync_quant_audit import guardrail_rows
from scripts.verify_release_parity import (
    DEFAULT_BENCHMARKS_DIR,
    DEFAULT_MODEL_DIR,
    TASKS,
    check_artifacts,
    check_benchmarks,
)
from weightless.router import QUANTS
from weightless.task_schema import load_task_config

TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\ledger-audit")
REPORT_NAME = "gate-ledger-audit.json"
PROVENANCE_FIELDS = ("p95_latency_ms", "tokens_per_second", "peak_rss_bytes")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configured_tasks() -> dict[str, str]:
    return {
        path.stem: load_task_config(path).task_id
        for path in sorted(TASKS_DIR.glob("*.yaml"))
    }


def coverage(
    configured: dict[str, str],
    tasks: list[str],
    artifacts: dict,
    quants: list[str],
    benchmarks: dict,
) -> dict:
    """Every configured task accounted for, every measured quant backed."""
    labels = []
    problems = []
    for name in configured:
        if name not in tasks:
            labels.append(
                {"row": f"task:{name}", "label": f"unmeasured: task {name} configured but not audited"}
            )
    for task in tasks:
        for quant in quants:
            if f"{task}:{quant}" not in artifacts:
                problems.append(f"{task}:{quant} missing from artifacts")
    measured = {entry["quant"] for entry in benchmarks.get("measured", [])}
    backed = {
        key.rsplit(":", 1)[1]
        for key, entry in artifacts.items()
        if entry["status"] in {"verified", "mock"}
    }
    for quant in sorted(measured - backed):
        problems.append(f"{quant}: measured benchmarks without a verified artifact")
    return {
        "configured": sorted(configured),
        "audited": tasks,
        "labels": labels,
        "problems": problems,
        "ok": not problems,
    }


def provenance(artifacts: dict, benchmarks: dict) -> dict:
    """Re-derive every recorded checksum and benchmark figure from its source."""
    rows = []
    problems = []
    for entry in benchmarks.get("measured", []):
        path = Path(str(entry["report"]))
        if not path.is_file():
            problems.append(f"{path.name}: report recorded but missing")
            continue
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        recorded_tiers = payload.get("tiers") if isinstance(payload, dict) else None
        tier = next(
            (row for row in recorded_tiers or [] if isinstance(row, dict)), {}
        )
        rederived = all(
            tier.get(field) == entry.get(field) for field in PROVENANCE_FIELDS
        )
        rows.append({"source": path.name, "kind": "benchmark", "rederived": rederived})
        if not rederived:
            problems.append(f"{path.name}: recorded figures differ from the report")
    for key, entry in artifacts.items():
        if entry["status"] != "verified":
            continue
        path = Path(entry["path"])
        if not path.is_file():
            problems.append(f"{key}: artifact recorded but missing")
            continue
        rederived = sha256_file(path) == entry["sha256"]
        rows.append({"source": key, "kind": "artifact", "rederived": rederived})
        if not rederived:
            problems.append(f"{key}: sha256 does not reproduce")
    return {"rows": rows, "problems": problems, "ok": not problems}


def build_ledger(
    model_dir: Path, benchmarks_dir: Path, site_data: Path,
    quants: list[str], tasks: list[str], *, mock: bool,
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    gates = guardrail_rows(tasks)
    benchmarks = collect_benchmarks(benchmarks_dir, quants, mock=mock)
    coverage_report = coverage(
        configured_tasks(), tasks, artifacts["artifacts"], quants, benchmarks
    )
    provenance_report = provenance(artifacts["artifacts"], benchmarks)
    placeholders = check_benchmarks(benchmarks_dir, site_data, mock=mock)
    unmeasured = [
        {"row": key, "label": entry["label"]}
        for key, entry in artifacts["artifacts"].items()
        if entry.get("label")
    ]
    unmeasured.extend(coverage_report["labels"])
    ok = (
        artifacts["ok"]
        and all(entry["ok"] for entry in gates.values())
        and coverage_report["ok"]
        and provenance_report["ok"]
        and placeholders["ok"]
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/gate_ledger_audit.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "coverage": coverage_report,
        "provenance": provenance_report,
        "placeholders": placeholders,
        "unmeasured": unmeasured,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "tasks_ok": sum(1 for entry in gates.values() if entry["ok"]),
            "tasks_total": len(gates),
            "provenance_checked": len(provenance_report["rows"]),
            "coverage_labels": len(coverage_report["labels"]),
            "unmeasured_labels": len(unmeasured),
        },
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit the release ledger for coverage and provenance."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--site-data", type=Path, default=REPO_ROOT / "docs" / "data" / "benchmarks.json")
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

    ledger = build_ledger(
        args.model_dir, args.benchmarks_dir, args.site_data, quants, tasks, mock=args.mock
    )
    for task, entry in ledger["gates"].items():
        print(f"gate:{task:<13} {entry['passed']}/{entry['cases']} cases behave")
    coverage_entry = ledger["coverage"]
    print(
        f"coverage     {len(coverage_entry['audited'])} task(s) audited of "
        f"{len(coverage_entry['configured'])} configured, "
        f"{len(coverage_entry['labels'])} labelled gap(s)"
    )
    provenance_entry = ledger["provenance"]
    print(
        f"provenance   {sum(1 for row in provenance_entry['rows'] if row['rederived'])}"
        f"/{len(provenance_entry['rows'])} recorded values reproduce"
    )
    for problem in coverage_entry["problems"] + provenance_entry["problems"]:
        print(f"PROBLEM {problem}")
    summary = ledger["summary"]
    print(
        f"ledger audit: {summary['artifacts_verified']}/{summary['artifacts_total']} "
        f"artifacts verified, {summary['tasks_ok']}/{summary['tasks_total']} gates ok, "
        f"{summary['provenance_checked']} provenance check(s), "
        f"{summary['unmeasured_labels']} unmeasured label(s)"
    )
    print("ledger audit clean" if ledger["ok"] else "ledger audit FAILED")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if ledger["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
