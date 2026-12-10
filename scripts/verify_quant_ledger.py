#!/usr/bin/env python3
"""Verify the quant ledger against an explicit schema.

The ledger (artifacts, per-task gates, measured benchmarks, unmeasured
labels) is built and then validated as a *document*:

* every required top-level field is present with the right type,
* ``schema_version`` is the supported one,
* each artifact row is either verified (positive bytes, 64-hex SHA-256) or
  labelled ``unmeasured`` with no numbers,
* each gate row has non-negative counts, ``passed <= cases`` and a bool ok,
* each measured benchmark has a report, a requested quant and its figures,
* each unmeasured entry has a row and an ``unmeasured:`` label,
* the ``ok`` flag equals what the sections say.

A previously stored ledger at ``<output-dir>/quant-ledger.json`` is validated
too, and its schema version must be compatible. The freshly built ledger is
written back (unless --dry-run), so the next run re-validates it.

Usage:
    python scripts/verify_quant_ledger.py --dry-run
    python scripts/verify_quant_ledger.py --mock
    python scripts/verify_quant_ledger.py --quants Q4_K_M
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.publish_bench_ledger import collect_benchmarks
from scripts.sync_quant_audit import guardrail_rows
from scripts.verify_release_parity import check_artifacts
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-ledger")
LEDGER_NAME = "quant-ledger.json"
SCHEMA_VERSION = 1
ARTIFACT_STATUSES = {"verified", "missing", "mock"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def build_ledger(
    model_dir: Path, benchmarks_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    gates = guardrail_rows(tasks)
    benchmarks = collect_benchmarks(benchmarks_dir, quants, mock=mock)
    unmeasured = [
        {"row": key, "label": entry["label"]}
        for key, entry in artifacts["artifacts"].items()
        if entry.get("label")
    ]
    unmeasured.extend(
        {"row": "benchmarks", "label": f"unmeasured: mock-only report {name}"}
        for name in benchmarks["mock_reports"]
    )
    ok = (
        artifacts["ok"]
        and all(entry["ok"] for entry in gates.values())
        and not benchmarks["placeholder_problems"]
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "scripts/verify_quant_ledger.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "benchmarks": benchmarks,
        "unmeasured": unmeasured,
        "ok": ok,
    }


def validate_ledger(ledger: dict) -> list[str]:
    """Schema and cross-field problems in one ledger document."""
    problems: list[str] = []
    expected_types = {
        "schema_version": int,
        "generated_by": str,
        "mock": bool,
        "quants": list,
        "tasks": list,
        "artifacts": dict,
        "gates": dict,
        "benchmarks": dict,
        "unmeasured": list,
        "ok": bool,
    }
    for key, kind in expected_types.items():
        if key not in ledger:
            problems.append(f"missing top-level field {key}")
        elif not isinstance(ledger[key], kind):
            problems.append(f"{key} must be {kind.__name__}")
    if ledger.get("schema_version") != SCHEMA_VERSION:
        problems.append(
            f"schema_version {ledger.get('schema_version')!r} is not {SCHEMA_VERSION}"
        )
    for key, entry in (ledger.get("artifacts") or {}).items():
        if not isinstance(entry, dict):
            problems.append(f"{key}: artifact row is not an object")
            continue
        status = entry.get("status")
        if status not in ARTIFACT_STATUSES:
            problems.append(f"{key}: unknown status {status!r}")
        elif status == "verified":
            if not isinstance(entry.get("bytes"), int) or entry["bytes"] <= 0:
                problems.append(f"{key}: verified without a positive byte size")
            if not SHA256_RE.match(str(entry.get("sha256", ""))):
                problems.append(f"{key}: verified without a 64-hex SHA-256")
        else:
            if not str(entry.get("label", "")).startswith("unmeasured:"):
                problems.append(f"{key}: unmeasured row without a label")
            if entry.get("bytes") is not None or entry.get("sha256"):
                problems.append(f"{key}: unmeasured row carries numbers")
    for task, entry in (ledger.get("gates") or {}).items():
        if not isinstance(entry.get("ok"), bool):
            problems.append(f"gate {task}: ok must be bool")
        for field in ("cases", "passed"):
            value = entry.get(field)
            if not isinstance(value, int) or value < 0:
                problems.append(f"gate {task}: {field} must be a non-negative int")
        cases, passed = entry.get("cases"), entry.get("passed")
        if isinstance(cases, int) and isinstance(passed, int) and passed > cases:
            problems.append(f"gate {task}: passed exceeds cases")
    for entry in (ledger.get("benchmarks") or {}).get("measured", []):
        for field in ("report", "quant", "p95_latency_ms", "tokens_per_second"):
            if entry.get(field) is None:
                problems.append(f"benchmark {entry.get('report')}: missing {field}")
        if entry.get("quant") not in (ledger.get("quants") or []):
            problems.append(f"benchmark {entry.get('report')}: quant {entry.get('quant')!r} not requested")
    for item in ledger.get("unmeasured") or []:
        if not isinstance(item.get("row"), str) or not item.get("row"):
            problems.append("unmeasured entry without a row")
        if not str(item.get("label", "")).startswith("unmeasured:"):
            problems.append(f"unmeasured entry {item.get('row')}: bad label")
    artifacts_ok = all(
        entry.get("status") in {"verified", "mock"}
        for entry in (ledger.get("artifacts") or {}).values()
        if isinstance(entry, dict)
    )
    expected_ok = (
        artifacts_ok
        and all(entry.get("ok") for entry in (ledger.get("gates") or {}).values())
        and not (ledger.get("benchmarks") or {}).get("placeholder_problems")
    )
    if ledger.get("ok") != expected_ok:
        problems.append(f"ok: recorded {ledger.get('ok')}, sections say {expected_ok}")
    return problems


def read_ledger(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def verify_stored(stored: dict | None) -> dict:
    """A stored ledger must validate and share the current schema version."""
    if stored is None:
        return {"existing": False, "compatible": None, "problems": []}
    problems = validate_ledger(stored)
    compatible = stored.get("schema_version") == SCHEMA_VERSION
    if not compatible:
        problems.insert(
            0,
            f"stored schema_version {stored.get('schema_version')!r} is not {SCHEMA_VERSION}",
        )
    return {"existing": True, "compatible": compatible, "problems": problems}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify the quant ledger against an explicit schema."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--ledger", type=Path, help="stored ledger to validate (default: output dir)")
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
        args.model_dir, args.benchmarks_dir, quants, tasks, mock=args.mock
    )
    problems = validate_ledger(ledger)
    stored_path = args.ledger or (None if args.mock else args.output_dir / LEDGER_NAME)
    stored = verify_stored(read_ledger(stored_path) if stored_path else None)
    artifacts = ledger["artifacts"]
    verified = sum(1 for entry in artifacts.values() if entry["status"] == "verified")
    print(f"ledger schema {len(problems)} problem(s) at version {SCHEMA_VERSION}")
    for problem in problems:
        print(f"INVALID {problem}")
    if not stored["existing"]:
        print("stored ledger: none to validate")
    else:
        print(
            f"stored ledger: compatible={stored['compatible']}, "
            f"{len(stored['problems'])} problem(s)"
        )
        for problem in stored["problems"]:
            print(f"INVALID {problem}")
    print(
        f"quant ledger: {verified}/{len(artifacts)} artifacts verified, "
        f"{len(ledger['unmeasured'])} unmeasured label(s)"
    )
    ok = not problems and (not stored["existing"] or not stored["problems"])
    print("quant ledger verified" if ok else "quant ledger FAILED")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0 if ok else 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / LEDGER_NAME
    path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"ledger: {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
