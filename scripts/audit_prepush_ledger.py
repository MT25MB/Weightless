#!/usr/bin/env python3
"""Pre-push audit of the quantization and benchmark ledger.

Runs the checks that matter before pushing docs or a release:

* artifacts   - each requested Q8_0/Q4_K_M GGUF resolves, is non-empty and
                gets a SHA-256; missing or mocked rows stay labelled.
* fingerprints - the newest measured benchmark per quant must have run on the
                artifact currently on disk (same byte size); a stale report
                is a failure, not a footnote.
* placeholders - reports keep explicit mock/measured labels and unmeasured
                rows never carry numbers.

The compact report goes under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/audit_prepush_ledger.py --dry-run
    python scripts/audit_prepush_ledger.py --mock
    python scripts/audit_prepush_ledger.py --quants Q4_K_M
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

from scripts.sync_artifact_integrity import newest_report_fingerprints, reconcile
from scripts.verify_release_parity import check_artifacts, check_benchmarks
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.json"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\prepush-ledger")
REPORT_NAME = "prepush-ledger.json"


def build_audit(
    model_dir: Path, benchmarks_dir: Path, site_data: Path,
    quants: list[str], tasks: list[str], *, mock: bool,
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    fingerprints = {} if mock else newest_report_fingerprints(benchmarks_dir)
    reconciliation = reconcile(artifacts["artifacts"], fingerprints, quants)
    placeholders = check_benchmarks(benchmarks_dir, site_data, mock=mock)
    stale = [row for row in reconciliation if row["status"] == "stale"]
    unmeasured = [
        {"row": key, "label": entry["label"]}
        for key, entry in artifacts["artifacts"].items()
        if entry.get("label")
    ]
    unmeasured.extend(
        {"row": f"reconcile:{row['quant']}", "label": row["detail"]}
        for row in reconciliation
        if row["status"] == "unmeasured" and row["detail"]
    )
    ok = artifacts["ok"] and not stale and placeholders["ok"]
    return {
        "schema_version": 1,
        "generated_by": "scripts/audit_prepush_ledger.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "reconciliation": reconciliation,
        "placeholders": placeholders,
        "unmeasured": unmeasured,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "reconciled": sum(1 for row in reconciliation if row["status"] == "match"),
            "stale": len(stale),
            "unmeasured_labels": len(unmeasured),
        },
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pre-push audit of the quantization and benchmark ledger."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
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

    audit = build_audit(
        args.model_dir, args.benchmarks_dir, args.site_data, quants, tasks, mock=args.mock
    )
    for row in audit["reconciliation"]:
        print(
            f"{row['quant']:<7} {row['status']:<11} disk={row['disk_bytes'] or '-'} "
            f"{row['detail'] or ''}"
        )
    summary = audit["summary"]
    print(
        f"{summary['artifacts_verified']}/{summary['artifacts_total']} artifacts verified | "
        f"{summary['reconciled']} reconciled, {summary['stale']} stale | "
        f"{summary['unmeasured_labels']} unmeasured label(s)"
    )
    for item in audit["unmeasured"][:5]:
        print(f"  {item['row']}: {item['label']}")
    print("pre-push ledger clean" if audit["ok"] else "pre-push ledger FAILED")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if audit["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
