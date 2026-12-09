#!/usr/bin/env python3
"""Sync one ledger from artifacts, gates and benchmarks, with cross-checks.

Sections:

* artifacts - per task/quant GGUF status (verified with SHA-256, or an
              explicit ``unmeasured`` label).
* gates     - per-task deterministic gate outcome after think stripping.
* benchmarks - measured entries per quant, plus mock-only and unlabelled
              reports; unmeasured rows never carry numbers.

Cross-section invariants (the part no single section can see):

* a measured benchmark for a quant with no verified artifact is a failure,
* a verified artifact with no measured benchmark gets an ``unmeasured``
  label (not a failure - absence is stated, not invented),
* every gate must be ok.

``--dry-run`` diffs against the stored ledger and prints what would change.

Usage:
    python scripts/gate_ledger_sync.py --dry-run
    python scripts/gate_ledger_sync.py --mock --dry-run
    python scripts/gate_ledger_sync.py --quants Q4_K_M --tasks cli_helper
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
from scripts.sync_quant_audit import guardrail_rows
from scripts.verify_release_parity import check_artifacts
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\ledger-sync")
LEDGER_NAME = "ledger-sync.json"


def cross_checks(artifacts: dict, gates: dict, benchmarks: dict, quants: list[str]) -> dict:
    """Invariants that span the three sections."""
    measured_quants = {entry["quant"] for entry in benchmarks["measured"]}
    verified_quants = {
        key.rsplit(":", 1)[1]
        for key, entry in artifacts.items()
        if entry["status"] == "verified"
    }
    problems = [
        f"benchmark for {quant} but no verified artifact" for quant in sorted(measured_quants - verified_quants)
    ] + [f"gate not ok: {task}" for task, entry in gates.items() if not entry["ok"]]
    labels = [
        {"row": f"artifact:{quant}", "label": f"unmeasured: verified {quant} artifact has no measured benchmark"}
        for quant in sorted(verified_quants - measured_quants)
    ]
    return {"ok": not problems, "problems": problems, "labels": labels}


def build_ledger(
    model_dir: Path, benchmarks_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    gates = guardrail_rows(tasks)
    benchmarks = collect_benchmarks(benchmarks_dir, quants, mock=mock)
    cross = cross_checks(artifacts["artifacts"], gates, benchmarks, quants)
    unmeasured = [
        {"row": key, "label": entry["label"]}
        for key, entry in artifacts["artifacts"].items()
        if entry.get("label")
    ]
    unmeasured.extend(
        {"row": "benchmarks", "label": f"unmeasured: mock-only report {name}"}
        for name in benchmarks["mock_reports"]
    )
    unmeasured.extend(cross["labels"])
    ok = (
        artifacts["ok"]
        and all(entry["ok"] for entry in gates.values())
        and not benchmarks["placeholder_problems"]
        and cross["ok"]
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/gate_ledger_sync.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "benchmarks": benchmarks,
        "cross_checks": cross,
        "unmeasured": unmeasured,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "tasks_ok": sum(1 for entry in gates.values() if entry["ok"]),
            "tasks_total": len(gates),
            "measured_benchmarks": len(benchmarks["measured"]),
            "cross_problems": len(cross["problems"]),
            "unmeasured_labels": len(unmeasured),
        },
        "ok": ok,
    }


def diff_ledgers(previous: dict | None, current: dict) -> dict:
    """Summary-level diff against the stored ledger."""
    if not previous:
        return {"existing": False, "summary_changes": {}, "unchanged": False}
    before = previous.get("summary") or {}
    after = current["summary"]
    changes = {
        key: [before.get(key), after.get(key)]
        for key in sorted(set(before) | set(after))
        if before.get(key) != after.get(key)
    }
    return {"existing": True, "summary_changes": changes, "unchanged": not changes}


def read_ledger(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync the artifact/gate/benchmark ledger with cross-checks."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="show the diff without writing")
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
    path = args.output_dir / LEDGER_NAME
    diff = diff_ledgers(read_ledger(path), ledger)
    summary = ledger["summary"]
    print(
        f"{summary['artifacts_verified']}/{summary['artifacts_total']} artifacts verified | "
        f"{summary['tasks_ok']}/{summary['tasks_total']} gates ok | "
        f"{summary['measured_benchmarks']} measured benchmark(s), "
        f"{summary['cross_problems']} cross problem(s), "
        f"{summary['unmeasured_labels']} unmeasured label(s)"
    )
    for item in ledger["unmeasured"][:5]:
        print(f"  {item['row']}: {item['label']}")
    for problem in ledger["cross_checks"]["problems"]:
        print(f"CROSS {problem}")
    if not diff["existing"]:
        print(f"sync: no stored ledger at {path}")
    elif diff["unchanged"]:
        print("sync: stored ledger already matches")
    else:
        print(f"sync: {len(diff['summary_changes'])} summary change(s)")
        for key, (before, after) in list(diff["summary_changes"].items())[:5]:
            print(f"  {key}: {before} -> {after}")
    print("ledger synced" if ledger["ok"] else "ledger NOT synced")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"ledger: {path}")
    return 0 if ledger["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
