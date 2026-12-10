#!/usr/bin/env python3
"""Sync artifact integrity: disk GGUFs vs benchmark fingerprints.

Three sources are reconciled per quant:

* the GGUF on disk (resolved per task, size + SHA-256),
* the newest measured benchmark report, which records the artifact size it
  actually ran against (``artifact_bytes``),
* the deterministic gate status per task and the placeholder honesty of
  every benchmark report.

A quant is ``match`` when the newest report's artifact size equals the file
on disk, ``stale`` when they differ (the report describes a different
artifact), and ``unmeasured`` with an explicit label when either side is
missing. Nothing is ever guessed: unmeasured rows carry no numbers.

Usage:
    python scripts/sync_artifact_integrity.py --dry-run
    python scripts/sync_artifact_integrity.py --mock
    python scripts/sync_artifact_integrity.py --quants Q4_K_M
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

from scripts.build_release_manifest import benchmark_quant
from scripts.publish_bench_ledger import collect_benchmarks
from scripts.sync_quant_audit import guardrail_rows
from scripts.verify_release_parity import check_artifacts
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\artifact-integrity")
REPORT_NAME = "artifact-integrity.json"
CANONICAL_QUANT = {"q8_0": "Q8_0", "q4_k_m": "Q4_K_M"}


def newest_report_fingerprints(benchmarks_dir: Path) -> dict[str, dict]:
    """Newest measured report per quant, with the artifact size it ran on."""
    newest: dict[str, dict] = {}
    if not benchmarks_dir.is_dir():
        return newest
    for path in benchmarks_dir.rglob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not (
            isinstance(payload, dict)
            and isinstance(payload.get("tiers"), list)
            and payload["tiers"]
            and isinstance(payload["tiers"][0], dict)
            and payload.get("mock") is False
        ):
            continue
        label = benchmark_quant(str(payload.get("model_path", "")))
        quant = CANONICAL_QUANT.get(label or "", label)
        tier = payload["tiers"][0]
        if quant is None or tier.get("artifact_bytes") is None:
            continue
        entry = {
            "report": path.as_posix(),
            "artifact_bytes": int(tier["artifact_bytes"]),
            "mtime": path.stat().st_mtime,
        }
        if quant not in newest or entry["mtime"] > newest[quant]["mtime"]:
            newest[quant] = entry
    return {
        quant: {"report": entry["report"], "artifact_bytes": entry["artifact_bytes"]}
        for quant, entry in newest.items()
    }


def reconcile(artifacts: dict, reports: dict, quants: list[str]) -> list[dict]:
    """Per quant: does the newest report describe the artifact on disk?"""
    rows = []
    for quant in quants:
        sizes = sorted(
            {
                entry["bytes"]
                for key, entry in artifacts.items()
                if key.endswith(f":{quant}") and entry.get("bytes")
            }
        )
        report = reports.get(quant)
        if not sizes:
            status, detail = "unmeasured", "unmeasured: no verified artifact on disk"
        elif report is None:
            status, detail = "unmeasured", "unmeasured: no measured report with artifact_bytes"
        elif report["artifact_bytes"] in sizes:
            status, detail = "match", None
        else:
            status, detail = (
                "stale",
                f"newest report ran on {report['artifact_bytes']} B but disk has {sizes}",
            )
        rows.append(
            {
                "quant": quant,
                "disk_bytes": sizes,
                "report": report,
                "status": status,
                "detail": detail,
            }
        )
    return rows


def build_snapshot(
    model_dir: Path, benchmarks_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    gates = guardrail_rows(tasks)
    benchmarks = collect_benchmarks(benchmarks_dir, quants, mock=bool(mock))
    reports = {} if mock else newest_report_fingerprints(benchmarks_dir)
    reconciliation = reconcile(artifacts["artifacts"], reports, quants)
    unmeasured = [
        {"row": key, "label": entry["label"]}
        for key, entry in artifacts["artifacts"].items()
        if entry.get("label")
    ]
    unmeasured.extend(
        {"row": f"reconcile:{row['quant']}", "label": row["detail"]}
        for row in reconciliation
        if row["status"] == "unmeasured"
    )
    stale = [row for row in reconciliation if row["status"] == "stale"]
    ok = (
        artifacts["ok"]
        and all(entry["ok"] for entry in gates.values())
        and not benchmarks["placeholder_problems"]
        and not stale
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/sync_artifact_integrity.py",
        "mock": mock,
        "model_dir": str(model_dir),
        "benchmarks_dir": str(benchmarks_dir),
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "benchmarks": {
            key: value for key, value in benchmarks.items() if key != "measured"
        },
        "reconciliation": reconciliation,
        "unmeasured": unmeasured,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "tasks_ok": sum(1 for entry in gates.values() if entry["ok"]),
            "tasks_total": len(gates),
            "reconciled": sum(1 for row in reconciliation if row["status"] == "match"),
            "stale": len(stale),
            "unmeasured_labels": len(unmeasured),
        },
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reconcile disk artifacts with benchmark fingerprints."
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

    snapshot = build_snapshot(
        args.model_dir, args.benchmarks_dir, quants, tasks, mock=args.mock
    )
    for row in snapshot["reconciliation"]:
        print(
            f"{row['quant']:<7} {row['status']:<11} "
            f"disk={row['disk_bytes'] or '-'} report={row['report'] or '-'} "
            f"{row['detail'] or ''}"
        )
    summary = snapshot["summary"]
    print(
        f"{summary['artifacts_verified']}/{summary['artifacts_total']} artifacts verified | "
        f"{summary['tasks_ok']}/{summary['tasks_total']} gates ok | "
        f"{summary['reconciled']} reconciled, {summary['stale']} stale, "
        f"{summary['unmeasured_labels']} unmeasured label(s)"
    )
    for item in snapshot["unmeasured"][:5]:
        print(f"  {item['row']}: {item['label']}")
    print("integrity synced" if snapshot["ok"] else "integrity NOT synced")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    print(f"snapshot: {out}")
    return 0 if snapshot["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
