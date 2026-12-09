#!/usr/bin/env python3
"""Ledger honesty gate: placeholders must be labelled, consistent and empty.

Sections:

* artifacts    - each requested Q8_0/Q4_K_M GGUF resolves, is non-empty and
                 gets a SHA-256; missing or mocked rows stay labelled.
* gates        - per-task deterministic gate after think stripping (mkdir
                 allow-list, safe CLI, strict JSON, valid regex).
* placeholders - the full inventory of unmeasured rows (artifacts, mock-only
                 reports, coverage gaps): every label must start with
                 ``unmeasured:`` and is grouped into reason families.
* contradictions - a measured benchmark for a quant without a verified
                 artifact, or a hardware tier the site calls unmeasured while
                 a measured report recorded it.
* benchmarks   - reports keep explicit mock/measured labels and unmeasured
                 rows never carry numbers.

Usage:
    python scripts/gate_ledger_honesty.py --dry-run
    python scripts/gate_ledger_honesty.py --mock
    python scripts/gate_ledger_honesty.py --quants Q4_K_M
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
from scripts.verify_release_parity import (
    DEFAULT_BENCHMARKS_DIR,
    DEFAULT_MODEL_DIR,
    TASKS,
    check_artifacts,
    check_benchmarks,
)
from weightless.router import QUANTS

TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\ledger-honesty")
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.json"
REPORT_NAME = "gate-ledger-honesty.json"
PREFIX = "unmeasured: "


def configured_task_names() -> list[str]:
    return sorted(path.stem for path in TASKS_DIR.glob("*.yaml"))


def coverage_labels(tasks: list[str]) -> list[dict]:
    return [
        {"source": "coverage", "row": f"task:{name}", "label": f"{PREFIX}task {name} configured but not audited"}
        for name in configured_task_names()
        if name not in tasks
    ]


def placeholder_inventory(artifacts: dict, benchmarks: dict, tasks: list[str]) -> list[dict]:
    """Every unmeasured row with its source and label."""
    items = [
        {"source": "artifact", "row": key, "label": entry["label"]}
        for key, entry in artifacts.items()
        if entry.get("label")
    ]
    items.extend(
        {"source": "benchmark", "row": name, "label": f"{PREFIX}mock-only report {name}"}
        for name in benchmarks["mock_reports"]
    )
    items.extend(coverage_labels(tasks))
    return items


def placeholder_problems(inventory: list[dict]) -> list[str]:
    """Every placeholder must be explicitly labelled."""
    return [
        f"{item['source']}:{item['row']}: label does not start with 'unmeasured:'"
        for item in inventory
        if not str(item["label"]).startswith(PREFIX)
    ]


def placeholder_family(label: str) -> str:
    text = label.removeprefix(PREFIX).casefold()
    if "mock" in text:
        return "mock"
    if "no benchmark" in text:
        return "missing_benchmark"
    if "no verified" in text or "lacks" in text or "empty artifact" in text:
        return "missing_artifact"
    if any(word in text for word in ("not audited", "not documented", "not a configured", "configured but")):
        return "coverage"
    return "other"


def placeholder_families(inventory: list[dict]) -> dict:
    families: dict[str, int] = {}
    for item in inventory:
        family = placeholder_family(item["label"])
        families[family] = families.get(family, 0) + 1
    return dict(sorted(families.items()))


def contradictions(
    artifacts: dict, benchmarks: dict, site_payload: dict | None
) -> list[str]:
    """The same thing must not be measured somewhere and unmeasured elsewhere."""
    problems = []
    measured_quants = {entry["quant"] for entry in benchmarks["measured"]}
    for quant in sorted(measured_quants):
        statuses = {
            entry["status"] for key, entry in artifacts.items() if key.endswith(f":{quant}")
        }
        if statuses and "verified" not in statuses:
            problems.append(f"{quant}: measured benchmarks but no verified artifact")
    measured_tiers = {
        str(entry["tier"]) for entry in benchmarks["measured"] if entry.get("tier")
    }
    for row in ((site_payload or {}).get("tiers") or []):
        tier = str(row.get("tier") or "")
        if row.get("measured") is False and tier in measured_tiers and row.get("p95_latency_ms") is None:
            problems.append(f"{tier}: site labels it unmeasured but a measured report recorded it")
    return problems


def build_ledger(
    model_dir: Path, benchmarks_dir: Path, site_data: Path,
    quants: list[str], tasks: list[str], *, mock: bool,
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    gates = guardrail_rows(tasks)
    benchmarks = collect_benchmarks(benchmarks_dir, quants, mock=mock)
    inventory = placeholder_inventory(artifacts["artifacts"], benchmarks, tasks)
    label_problems = placeholder_problems(inventory)
    site_payload = (
        json.loads(site_data.read_text(encoding="utf-8-sig"))
        if site_data.is_file() and not mock
        else None
    )
    conflicts = contradictions(artifacts["artifacts"], benchmarks, site_payload)
    placeholders = check_benchmarks(benchmarks_dir, site_data, mock=mock)
    ok = (
        artifacts["ok"]
        and all(entry["ok"] for entry in gates.values())
        and not label_problems
        and not conflicts
        and placeholders["ok"]
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/gate_ledger_honesty.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "placeholders": {
            "rows": len(inventory),
            "items": inventory,
            "families": placeholder_families(inventory),
            "problems": label_problems,
            "ok": not label_problems,
        },
        "contradictions": {"problems": conflicts, "ok": not conflicts},
        "benchmarks": placeholders,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "tasks_ok": sum(1 for entry in gates.values() if entry["ok"]),
            "tasks_total": len(gates),
            "placeholders": len(inventory),
            "label_problems": len(label_problems),
            "contradictions": len(conflicts),
        },
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ledger honesty gate: labelled, consistent, number-free placeholders."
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

    ledger = build_ledger(
        args.model_dir, args.benchmarks_dir, args.site_data, quants, tasks, mock=args.mock
    )
    for task, entry in ledger["gates"].items():
        print(f"gate:{task:<13} {entry['passed']}/{entry['cases']} cases behave")
    placeholders = ledger["placeholders"]
    print(
        f"placeholders {placeholders['rows']} row(s) in families "
        f"{placeholders['families']}, {len(placeholders['problems'])} label problem(s)"
    )
    for problem in placeholders["problems"]:
        print(f"BAD LABEL {problem}")
    for problem in ledger["contradictions"]["problems"]:
        print(f"CONTRADICTION {problem}")
    summary = ledger["summary"]
    print(
        f"ledger honesty: {summary['artifacts_verified']}/{summary['artifacts_total']} "
        f"artifacts verified, {summary['tasks_ok']}/{summary['tasks_total']} gates ok, "
        f"{summary['placeholders']} placeholder(s), {summary['contradictions']} contradiction(s)"
    )
    print("ledger honest" if ledger["ok"] else "ledger honesty FAILED")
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
