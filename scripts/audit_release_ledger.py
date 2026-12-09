#!/usr/bin/env python3
"""Audit the release ledger as a flat, queryable trail of checks.

Every check becomes one item with a status:

* artifact items - pass when the requested task/quant GGUF is verified
                   (bytes + SHA-256 evidence), warn when mocked, fail when
                   missing (with an explicit ``unmeasured`` label).
* gate items     - pass when the task's deterministic gate behaves after
                   think stripping.
* benchmark items - pass when a measured (non-mock) entry exists for the
                   quant, warn with an ``unmeasured`` label when it does not.
* honesty items  - fail for every unmeasured benchmark row that carries
                   numbers or every report without consistent labelling.

Summary counts make the ledger machine-checkable; ``ok`` means no failures.

Usage:
    python scripts/audit_release_ledger.py --dry-run
    python scripts/audit_release_ledger.py --mock
    python scripts/audit_release_ledger.py --quants Q4_K_M --tasks cli_helper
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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\release-ledger-audit")
REPORT_NAME = "release-ledger-audit.json"


def artifact_items(artifacts: dict, quants: list[str], tasks: list[str]) -> list[dict]:
    items = []
    for task in tasks:
        for quant in quants:
            key = f"{task}:{quant}"
            entry = artifacts.get(key) or {"status": "missing", "label": "unmeasured: absent"}
            if entry["status"] == "verified":
                items.append(
                    {
                        "item": f"artifact:{key}",
                        "kind": "artifact",
                        "status": "pass",
                        "label": None,
                        "evidence": {"bytes": entry["bytes"], "sha256": entry["sha256"][:12]},
                    }
                )
            elif entry["status"] == "mock":
                items.append(
                    {
                        "item": f"artifact:{key}",
                        "kind": "artifact",
                        "status": "warn",
                        "label": entry["label"],
                        "evidence": {"mock": True},
                    }
                )
            else:
                items.append(
                    {
                        "item": f"artifact:{key}",
                        "kind": "artifact",
                        "status": "fail",
                        "label": entry.get("label", "unmeasured: missing artifact"),
                        "evidence": None,
                    }
                )
    return items


def gate_items(gates: dict) -> list[dict]:
    return [
        {
            "item": f"gate:{task}",
            "kind": "gate",
            "status": "pass" if entry["ok"] else "fail",
            "label": None if entry["ok"] else f"gate check incomplete for {task}",
            "evidence": {"cases": entry["cases"], "passed": entry["passed"]},
        }
        for task, entry in gates.items()
    ]


def benchmark_items(benchmarks: dict, quants: list[str]) -> list[dict]:
    by_quant: dict[str, int] = {}
    for entry in benchmarks["measured"]:
        by_quant[entry["quant"]] = by_quant.get(entry["quant"], 0) + 1
    items = []
    for quant in quants:
        if quant in by_quant:
            items.append(
                {
                    "item": f"benchmark:{quant}",
                    "kind": "benchmark",
                    "status": "pass",
                    "label": None,
                    "evidence": {"entries": by_quant[quant]},
                }
            )
        else:
            items.append(
                {
                    "item": f"benchmark:{quant}",
                    "kind": "benchmark",
                    "status": "warn",
                    "label": f"unmeasured: no measured benchmark entry for {quant}",
                    "evidence": None,
                }
            )
    for problem in benchmarks["placeholder_problems"]:
        items.append(
            {
                "item": f"honesty:{problem}",
                "kind": "honesty",
                "status": "fail",
                "label": None,
                "evidence": {"problem": problem},
            }
        )
    return items


def summarize(items: list[dict]) -> dict:
    counts = {"pass": 0, "warn": 0, "fail": 0}
    for item in items:
        counts[item["status"]] += 1
    return {"items": len(items), **counts, "ok": counts["fail"] == 0}


def build_audit(
    model_dir: Path, benchmarks_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    items = artifact_items(artifacts["artifacts"], quants, tasks)
    items.extend(gate_items(guardrail_rows(tasks)))
    items.extend(benchmark_items(collect_benchmarks(benchmarks_dir, quants, mock=mock), quants))
    summary = summarize(items)
    return {
        "schema_version": 1,
        "generated_by": "scripts/audit_release_ledger.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "items": items,
        "summary": summary,
        "ok": summary["ok"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit the release ledger as a flat trail of checks."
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

    audit = build_audit(
        args.model_dir, args.benchmarks_dir, quants, tasks, mock=args.mock
    )
    for item in audit["items"]:
        if item["label"]:
            detail = item["label"]
        elif item["evidence"]:
            detail = json.dumps(item["evidence"])
        else:
            detail = ""
        print(f"{item['status'].upper():<5} {item['item']:<40} {detail}")
    summary = audit["summary"]
    print(
        f"ledger audit: {summary['items']} item(s) - {summary['pass']} pass, "
        f"{summary['warn']} warn, {summary['fail']} fail"
    )
    print("audit clean" if audit["ok"] else "audit FAILED")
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
