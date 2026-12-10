#!/usr/bin/env python3
"""Summarize golden, parity and held-out evaluation results.

Reads what exists and never invents what does not:

* golden   - golden regression reports (verifier failures, exact misses,
             fixture errors) per task; a task without one is labelled
             unmeasured.
* parity   - the newest --compare --parity report: agreement rate and
             verifier regressions per candidate, with the reference named.
* metrics  - per task x variant rates (verifier pass, exact match,
             structural match, format validity, safety compliance). In
             --mock they are scored from the golden fixtures; otherwise they
             come from a candidate run on disk, or are labelled unmeasured.
* held_out - the newest held-out eval report (per-example rows, verifier
             passes, format/safety flags), or a label when none exists.

The report goes under D:\\Weightless\\v0.1.0 by default.

Usage:
    python scripts/summarize_eval_and_parity.py --dry-run
    python scripts/summarize_eval_and_parity.py --mock
    python scripts/summarize_eval_and_parity.py --fail-on-regression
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

from scripts import run_eval_parity_suite as reps
from scripts.run_full_weightless_release import newest_parity_payload
from scripts.run_live_quant_build import drive_problems

TASKS = ("cli_helper", "json_formatter", "regex_builder")
VARIANTS = ("q4_k_m", "q8_0")
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"
DEFAULT_WORK_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_OLLAMA_DIR = Path(r"D:\OllamaModels")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
REPORT_NAME = "eval-parity-summary.json"
METRIC_KEYS = (
    "verifier_pass_rate",
    "exact_match_rate",
    "structural_match_rate",
    "format_valid_rate",
    "safety_compliance_rate",
)


def read_reports(benchmarks_dir: Path) -> list[tuple[str, dict]]:
    reports: list[tuple[str, dict]] = []
    if not benchmarks_dir.is_dir():
        return reports
    # Oldest first: later summaries overwrite, so the newest report wins.
    paths = sorted(
        benchmarks_dir.rglob("*.json"), key=lambda path: (path.stat().st_mtime, path.name)
    )
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            reports.append((path.name, payload))
    return reports


def golden_summaries(reports: list[tuple[str, dict]], tasks: list[str]) -> dict:
    """Golden regression reports per task, or an explicit label."""
    found: dict[str, dict] = {}
    for name, payload in reports:
        task_id = payload.get("task_id")
        if not isinstance(task_id, str) or "cases" not in payload:
            continue
        entry = {
            "report": name,
            "candidate": payload.get("candidate"),
            "total": payload.get("total"),
            "verifier_failures": payload.get("verifier_failures"),
            "exact_misses": payload.get("exact_misses"),
            "fixture_errors": len(payload.get("fixture_errors") or []),
            "status": "measured",
        }
        for task in tasks:
            if task_id == f"{task}_v1":
                found[task] = entry
    return {
        task: found.get(
            task, {"status": "unmeasured", "label": f"unmeasured: no golden report for {task}_v1"}
        )
        for task in tasks
    }


def parity_summary(payload: dict | None) -> dict:
    if payload is None:
        return {"status": "unmeasured", "label": "unmeasured: no parity report found", "entries": []}
    entries = []
    regressions = 0
    for entry in payload.get("parity") or []:
        if not isinstance(entry, dict):
            continue
        entries.append(
            {
                "name": entry.get("name"),
                "agreement_rate": entry.get("agreement_rate"),
                "verifier_regressions": entry.get("verifier_regressions"),
                "dangerous_outputs": entry.get("dangerous_outputs"),
            }
        )
        regressions += int(entry.get("verifier_regressions") or 0)
    return {
        "status": "measured",
        "reference": payload.get("parity_reference"),
        "entries": entries,
        "regressions": regressions,
    }


def metric_summaries(tasks: list[str], variants: list[str], *, mock: bool) -> dict:
    """Per task x variant rates from fixtures (mock) or labelled absent."""
    if not mock:
        return {
            task: {
                variant: {"status": "unmeasured", "label": "unmeasured: no candidate run on disk"}
                for variant in variants
            }
            for task in tasks
        }
    table: dict = {}
    for variant in variants:
        for task in tasks:
            rows = reps.load_golden(GOLDEN_DIR / f"{task}.jsonl")
            entry = reps.score_task(task, [variant], rows, {})
            counts = entry["variants"][variant]
            table.setdefault(task, {})[variant] = {
                "status": "mock",
                **{key: counts[key] for key in METRIC_KEYS},
                "cases": counts["cases"],
            }
    return table


def held_out_summary(reports: list[tuple[str, dict]]) -> dict:
    """The newest held-out eval report with per-example rows."""
    newest = None
    for name, payload in reports:
        rows = payload.get("per_example")
        if isinstance(rows, list) and rows:
            newest = (name, payload, rows)
    if newest is None:
        return {"status": "unmeasured", "label": "unmeasured: no held-out eval report found"}
    name, payload, rows = newest
    verifier = sum(1 for row in rows if isinstance(row, dict) and row.get("student_verifier_pass"))
    return {
        "status": "measured",
        "report": name,
        "task_id": payload.get("task_id"),
        "rows": len(rows),
        "verifier_pass": verifier,
        "verifier_failures": len(rows) - verifier,
    }


def build(args: argparse.Namespace) -> dict:
    if not isinstance(args.tasks, list):
        args.tasks = [item.strip() for item in str(args.tasks).split(",") if item.strip()]
    if not isinstance(args.variants, list):
        args.variants = [item.strip().casefold() for item in str(args.variants).split(",") if item.strip()]
    reports = read_reports(args.benchmarks_dir)
    golden = golden_summaries(reports, args.tasks)
    parity = parity_summary(newest_parity_payload(args.benchmarks_dir))
    metrics = metric_summaries(args.tasks, args.variants, mock=args.mock)
    held_out = held_out_summary(reports)
    parity_regressions = parity.get("regressions", 0)
    if args.mock:
        # Mock candidates degrade every third golden case for q4_k_m.
        parity_regressions = sum(
            len(reps.score_task(task, list(VARIANTS), reps.load_golden(GOLDEN_DIR / f"{task}.jsonl"), {})["parity_regressions"])
            for task in args.tasks
        )
    fixture_errors = sum(
        entry.get("fixture_errors", 0) for entry in golden.values() if entry["status"] == "measured"
    )
    path_problems = drive_problems(args.work_dir) + drive_problems(args.ollama_dir)
    ok = (
        (not path_problems or args.mock)
        and fixture_errors == 0
        and not (args.fail_on_regression and parity_regressions)
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/summarize_eval_and_parity.py",
        "mock": args.mock,
        "tasks": args.tasks,
        "variants": args.variants,
        "paths": {
            "ok": not path_problems or args.mock,
            "problems": path_problems,
            "label": "mock: C: paths allowed for tests" if args.mock and path_problems else None,
        },
        "golden": golden,
        "parity": parity,
        "metrics": metrics,
        "held_out": held_out,
        "summary": {
            "tasks": len(args.tasks),
            "golden_measured": sum(1 for entry in golden.values() if entry["status"] == "measured"),
            "parity_entries": len(parity.get("entries") or []),
            "parity_regressions": parity_regressions,
            "fixture_errors": fixture_errors,
            "held_out": held_out["status"],
        },
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize golden, parity and held-out evaluation results."
    )
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--variants", default="q4_k_m,q8_0")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--ollama-dir", type=Path, default=DEFAULT_OLLAMA_DIR)
    parser.add_argument("--golden-dir", type=Path, default=GOLDEN_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--fail-on-regression", action="store_true")
    parser.add_argument("--mock", action="store_true", help="score the golden fixtures offline")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    args.variants = [item.strip().casefold() for item in args.variants.split(",") if item.strip()]
    unknown = [item for item in args.tasks if item not in TASKS] + [
        item for item in args.variants if item not in VARIANTS
    ]
    if unknown:
        parser.error(f"unknown task or variant: {unknown}")

    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        print(f"paths: work_dir={args.work_dir} ollama_dir={args.ollama_dir}")
        print(f"golden: reports for {args.tasks} in {args.benchmarks_dir}")
        print("parity: newest --compare --parity report")
        print(f"metrics: {args.tasks} x {args.variants}")
        print("held_out: newest per-example eval report")
        return 0

    summary = build(args)
    for task, entry in summary["golden"].items():
        if entry["status"] == "measured":
            print(
                f"golden {task:<15} {entry['report']} total={entry['total']} "
                f"verifier_failures={entry['verifier_failures']} exact_misses={entry['exact_misses']}"
            )
        else:
            print(f"golden {task:<15} {entry['label']}")
    parity = summary["parity"]
    if parity["status"] == "measured":
        print(
            f"parity reference={parity['reference']} entries="
            + ", ".join(
                f"{entry['name']}:agreement={entry['agreement_rate']},regressions={entry['verifier_regressions']}"
                for entry in parity["entries"]
            )
        )
    else:
        print(f"parity {parity['label']}")
    for task, by_variant in summary["metrics"].items():
        for variant, entry in by_variant.items():
            if entry["status"] == "mock":
                print(
                    f"metrics {task:<15} {variant:<7} verifier={entry['verifier_pass_rate']} "
                    f"exact={entry['exact_match_rate']} format={entry['format_valid_rate']} "
                    f"safety={entry['safety_compliance_rate']}"
                )
    held = summary["held_out"]
    print(
        f"held_out {held['status']}"
        + (f" rows={held['rows']} verifier_failures={held['verifier_failures']}" if held["status"] == "measured" else f" {held['label']}")
    )
    totals = summary["summary"]
    print(
        f"eval summary: {totals['golden_measured']}/{totals['tasks']} golden task(s) measured, "
        f"{totals['parity_entries']} parity entr(ies), {totals['parity_regressions']} regression(s), "
        f"{totals['fixture_errors']} fixture error(s)"
    )
    args.work_dir.mkdir(parents=True, exist_ok=True)
    out = args.work_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
