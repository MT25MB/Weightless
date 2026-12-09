#!/usr/bin/env python3
"""Sync the honesty ledger, refusing to publish dishonest or regressed data.

Builds the ledger from the artifacts, the per-task gates and the measured
benchmarks, then:

1. validates it (labels, figures, summary consistency);
2. compares it with the stored ledger and classifies every artifact
   transition as an improvement (unmeasured -> verified) or an evidence
   regression (verified -> unmeasured), and flags a shrinking set of
   measured benchmark entries;
3. refuses to write anything when the ledger is dishonest or evidence
   regressed, and exits 1;
4. otherwise writes it (unless --dry-run) and exits 1 only if artifacts are
   still missing.

Usage:
    python scripts/sync_ledger_honesty.py --dry-run
    python scripts/sync_ledger_honesty.py --mock --dry-run
    python scripts/sync_ledger_honesty.py --quants Q4_K_M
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
from scripts.verify_ledger_sync import label_problems
from scripts.verify_release_parity import check_artifacts
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\ledger-honesty-sync")
LEDGER_NAME = "ledger-honesty.json"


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
    ledger = {
        "schema_version": 1,
        "generated_by": "scripts/sync_ledger_honesty.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "benchmarks": benchmarks,
        "unmeasured": unmeasured,
        "ok": (
            artifacts["ok"]
            and all(entry["ok"] for entry in gates.values())
            and not benchmarks["placeholder_problems"]
        ),
    }
    problems = label_problems(ledger)
    ledger["honesty"] = {"problems": problems, "ok": not problems}
    ledger["summary"] = {
        "artifacts_verified": sum(
            1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
        ),
        "artifacts_total": len(artifacts["artifacts"]),
        "tasks_ok": sum(1 for entry in gates.values() if entry["ok"]),
        "tasks_total": len(gates),
        "measured_benchmarks": len(benchmarks["measured"]),
        "unmeasured_labels": len(unmeasured),
        "honesty_problems": len(problems),
    }
    return ledger


def fingerprints(ledger: dict) -> dict[str, str]:
    return {
        key: f"{entry['status']}:{entry.get('sha256') or entry.get('label') or ''}"
        for key, entry in ledger.get("artifacts", {}).items()
    }


def transitions(previous: dict | None, current: dict) -> dict:
    """Direction-aware comparison: evidence loss is a problem, gain is not."""
    if not previous:
        return {
            "existing": False,
            "improved": [],
            "regressed": [],
            "added": sorted(fingerprints(current)),
            "removed": [],
            "problems": [],
        }
    before, after = fingerprints(previous), fingerprints(current)
    improved = sorted(
        key
        for key in set(before) & set(after)
        if not before[key].startswith("verified") and after[key].startswith("verified")
    )
    regressed = sorted(
        key
        for key in set(before) & set(after)
        if before[key].startswith("verified") and not after[key].startswith("verified")
    )
    measured_before = len((previous.get("benchmarks") or {}).get("measured", []))
    measured_after = len(current.get("benchmarks", {}).get("measured", []))
    problems = [f"{key}: artifact evidence regressed" for key in regressed]
    if measured_after < measured_before:
        problems.append(
            f"measured benchmark entries shrank: {measured_before} -> {measured_after}"
        )
    return {
        "existing": True,
        "improved": improved,
        "regressed": regressed,
        "added": sorted(set(after) - set(before)),
        "removed": sorted(set(before) - set(after)),
        "measured_before": measured_before,
        "measured_after": measured_after,
        "problems": problems,
    }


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
        description="Sync the honesty ledger without publishing dishonest data."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="show the sync without writing")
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
    change = transitions(read_ledger(path), ledger)
    summary = ledger["summary"]
    print(
        f"{summary['artifacts_verified']}/{summary['artifacts_total']} artifacts verified | "
        f"{summary['tasks_ok']}/{summary['tasks_total']} gates ok | "
        f"{summary['measured_benchmarks']} measured benchmark(s), "
        f"{summary['unmeasured_labels']} unmeasured label(s), "
        f"{summary['honesty_problems']} honesty problem(s)"
    )
    for item in ledger["unmeasured"][:5]:
        print(f"  {item['row']}: {item['label']}")
    if not change["existing"]:
        print(f"sync: no stored ledger at {path}")
    else:
        print(
            f"sync: {len(change['improved'])} improved, {len(change['regressed'])} regressed, "
            f"{len(change['added'])} added, {len(change['removed'])} removed, "
            f"measured {change['measured_before']} -> {change['measured_after']}"
        )
    for problem in change["problems"]:
        print(f"REGRESSION {problem}")
    write_blocked = not ledger["honesty"]["ok"] or bool(change["problems"])
    if write_blocked:
        print("refusing to write: the ledger is dishonest or evidence regressed")
        return 1
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"ledger: {path}")
    return 0 if ledger["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
