#!/usr/bin/env python3
"""Re-sync the quantization audit snapshot with a change report.

The audit has three sections:

* artifacts  - per task/quant GGUF status (verified with SHA-256, or an
               explicit ``unmeasured`` label when missing or mocked).
* guardrails - per-task gate status after think stripping (mkdir allow-list,
               safe CLI, strict JSON, valid regex).
* benchmarks - measured (non-mock) report entries per quant, plus mock-only
               and unlabelled reports; unmeasured rows never carry numbers.

The snapshot is written to ``<output-dir>/quant-audit.json``. A previous
snapshot is re-read and diffed (added/removed/changed artifact rows, guardrail
flips, benchmark count changes), and ``--dry-run`` prints that diff without
writing - so a sync never silently rewrites history.

Usage:
    python scripts/sync_quant_audit.py --dry-run
    python scripts/sync_quant_audit.py
    python scripts/sync_quant_audit.py --mock --dry-run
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

from scripts.publish_bench_ledger import collect_benchmarks
from scripts.verify_release_parity import check_artifacts, check_gates
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-audit")
AUDIT_NAME = "quant-audit.json"


def guardrail_rows(tasks: list[str]) -> dict:
    """Per-task gate outcome, regrouped from the deterministic self-check."""
    result = check_gates(tasks)
    rows = {}
    for task in tasks:
        task_rows = [row for row in result["results"] if row["task"] == task]
        passed = sum(1 for row in task_rows if row["ok"])
        rows[task] = {
            "cases": len(task_rows),
            "passed": passed,
            "ok": bool(task_rows) and passed == len(task_rows),
        }
    return rows


def build_audit(
    model_dir: Path, benchmarks_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    guardrails = guardrail_rows(tasks)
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
        and all(entry["ok"] for entry in guardrails.values())
        and not benchmarks["placeholder_problems"]
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/sync_quant_audit.py",
        "mock": mock,
        "model_dir": str(model_dir),
        "benchmarks_dir": str(benchmarks_dir),
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "guardrails": guardrails,
        "benchmarks": benchmarks,
        "unmeasured": unmeasured,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "tasks_ok": sum(1 for entry in guardrails.values() if entry["ok"]),
            "tasks_total": len(guardrails),
            "measured_benchmarks": len(benchmarks["measured"]),
            "mock_reports": len(benchmarks["mock_reports"]),
            "unlabelled_reports": len(benchmarks["unlabelled_reports"]),
            "unmeasured_labels": len(unmeasured),
        },
        "ok": ok,
    }


def artifact_fingerprints(audit: dict) -> dict[str, str]:
    return {
        key: f"{entry['status']}:{entry.get('sha256') or entry.get('label') or ''}"
        for key, entry in audit.get("artifacts", {}).items()
    }


def diff_audits(previous: dict | None, current: dict) -> dict:
    """What changed between the stored snapshot and the new audit."""
    after = artifact_fingerprints(current)
    if not previous:
        return {
            "existing": False,
            "added": sorted(after),
            "removed": [],
            "changed": [],
            "guardrails_changed": [],
            "benchmarks_changed": False,
            "unchanged": False,
        }
    before = artifact_fingerprints(previous)
    shared = set(before) & set(after)
    guardrails_changed = sorted(
        task
        for task in set(current["guardrails"]) & set(previous.get("guardrails", {}))
        if current["guardrails"][task]["ok"] != previous["guardrails"][task]["ok"]
    )
    benchmarks_changed = (
        current["summary"]["measured_benchmarks"]
        != previous.get("summary", {}).get("measured_benchmarks")
        or current["benchmarks"]["measured"] != previous.get("benchmarks", {}).get("measured")
    )
    diff = {
        "existing": True,
        "added": sorted(set(after) - set(before)),
        "removed": sorted(set(before) - set(after)),
        "changed": sorted(key for key in shared if before[key] != after[key]),
        "guardrails_changed": guardrails_changed,
        "benchmarks_changed": benchmarks_changed,
    }
    diff["unchanged"] = not (
        diff["added"] or diff["removed"] or diff["changed"]
        or guardrails_changed or benchmarks_changed
    )
    return diff


def read_audit(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Re-sync the quantization audit snapshot with a change report."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="print the diff without writing")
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
        args.model_dir, args.benchmarks_dir, quants, tasks, mock=args.mock
    )
    path = args.output_dir / AUDIT_NAME
    diff = diff_audits(read_audit(path), audit)
    summary = audit["summary"]
    print(
        f"{summary['artifacts_verified']}/{summary['artifacts_total']} artifacts verified | "
        f"{summary['tasks_ok']}/{summary['tasks_total']} guardrails ok | "
        f"{summary['measured_benchmarks']} measured benchmark(s), "
        f"{summary['unmeasured_labels']} unmeasured label(s)"
    )
    for item in audit["unmeasured"][:5]:
        print(f"  {item['row']}: {item['label']}")
    if not diff["existing"]:
        print(f"sync: no previous snapshot at {path}; {len(diff['added'])} row(s) to add")
    elif diff["unchanged"]:
        print("sync: snapshot already up to date")
    else:
        print(
            f"sync: {len(diff['added'])} added, {len(diff['removed'])} removed, "
            f"{len(diff['changed'])} changed, {len(diff['guardrails_changed'])} guardrail flip(s), "
            f"benchmarks changed={diff['benchmarks_changed']}"
        )
        for key in diff["changed"][:5]:
            print(f"  changed: {key}")
    print("audit ready" if audit["ok"] else "audit NOT ready")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"audit: {path}")
    return 0 if audit["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
