#!/usr/bin/env python3
"""Consolidate artifacts, task checks and benchmark entries into one ledger.

The ledger has three sections:

* artifacts  - per task/quant GGUF status (verified with SHA-256, or an
               explicit ``unmeasured`` label when missing or mocked).
* task_checks - the deterministic gate outcome per task (think stripping,
               mkdir allow-list, safe CLI, strict JSON, valid regex).
* benchmarks  - measured (non-mock) report entries per quant, plus the
               reports that were only mock or lacked an explicit label.
               Unmeasured rows never carry numbers.

The summary is written as JSON and Markdown under
D:\\Weightless\\v0.1.0\\reports\\bench-ledger by default and never includes the
prompts or reports themselves.

Usage:
    python scripts/publish_bench_ledger.py --dry-run
    python scripts/publish_bench_ledger.py --mock
    python scripts/publish_bench_ledger.py --quants Q4_K_M --tasks cli_helper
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
from scripts.check_push_readiness import check_gates, placeholder_problems
from scripts.verify_release_parity import check_artifacts
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\bench-ledger")
JSON_NAME = "bench-ledger.json"
MD_NAME = "bench-ledger.md"
CANONICAL_QUANT = {"q8_0": "Q8_0", "q4_k_m": "Q4_K_M"}


def task_check_rows(tasks: list[str]) -> dict:
    """Per-task outcome of the deterministic gate self-check."""
    result = check_gates()
    rows = {}
    for task in tasks:
        task_rows = [row for row in result["results"] if row["task"] == task]
        passed = sum(1 for row in task_rows if row["ok"])
        rows[task] = {
            "cases": len(task_rows),
            "passed": passed,
            "ok": bool(task_rows) and passed == len(task_rows),
            "label": None if task_rows and passed == len(task_rows) else f"unmeasured: {task} gate check incomplete",
        }
    return rows


def collect_benchmarks(benchmarks_dir: Path, quants: list[str], *, mock: bool) -> dict:
    """Measured entries per quant, and labelled non-measured reports."""
    if mock:
        return {
            "measured": [],
            "mock_reports": ["mock-report.json"],
            "unlabelled_reports": [],
            "placeholder_problems": [],
            "warnings": [],
        }
    measured: list[dict] = []
    mock_reports: list[str] = []
    unlabelled: list[str] = []
    problems: list[str] = []
    if benchmarks_dir.is_dir():
        for path in sorted(benchmarks_dir.rglob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if not isinstance(payload, dict) or "tiers" not in payload:
                continue
            label = payload.get("mock")
            if label is True:
                mock_reports.append(path.name)
                continue
            if not isinstance(label, bool):
                unlabelled.append(path.name)
                continue
            problems.extend(f"{path.name}: {item}" for item in placeholder_problems(payload))
            label = benchmark_quant(str(payload.get("model_path", "")))
            quant = CANONICAL_QUANT.get(label or "", label)
            if quant not in quants:
                continue
            tier = payload["tiers"][0]
            measured.append(
                {
                    "report": path.as_posix(),
                    "quant": quant,
                    "tier": tier.get("tier"),
                    "p95_latency_ms": tier.get("p95_latency_ms"),
                    "tokens_per_second": tier.get("tokens_per_second"),
                    "peak_rss_bytes": tier.get("peak_rss_bytes"),
                }
            )
    return {
        "measured": measured,
        "mock_reports": mock_reports,
        "unlabelled_reports": unlabelled,
        "placeholder_problems": problems,
        "warnings": [f"{name}: missing explicit mock/measured label" for name in unlabelled],
    }


def build_ledger(
    model_dir: Path, benchmarks_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    checks = task_check_rows(tasks)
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
        and all(entry["ok"] for entry in checks.values())
        and not benchmarks["placeholder_problems"]
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/publish_bench_ledger.py",
        "mock": mock,
        "model_dir": str(model_dir),
        "benchmarks_dir": str(benchmarks_dir),
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "task_checks": checks,
        "benchmarks": benchmarks,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "tasks_ok": sum(1 for entry in checks.values() if entry["ok"]),
            "tasks_total": len(checks),
            "measured_benchmarks": len(benchmarks["measured"]),
            "mock_reports": len(benchmarks["mock_reports"]),
            "unlabelled_reports": len(benchmarks["unlabelled_reports"]),
            "unmeasured_labels": len(unmeasured),
        },
        "unmeasured": unmeasured,
        "ok": ok,
    }


def render_markdown(ledger: dict) -> str:
    summary = ledger["summary"]
    lines = [
        "# Benchmark ledger",
        "",
        f"- Mock: {'yes' if ledger['mock'] else 'no'}",
        f"- Model dir: `{ledger['model_dir']}`",
        f"- Benchmarks dir: `{ledger['benchmarks_dir']}`",
        f"- Quants: {', '.join(ledger['quants'])}",
        f"- Ready: {'yes' if ledger['ok'] else 'no'}",
        "",
        "## Artifacts",
        "",
        "| Task:Quant | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for key, entry in ledger["artifacts"].items():
        detail = (
            f"{entry['bytes']} B sha256={entry['sha256'][:12]}"
            if entry["status"] == "verified"
            else entry.get("label", entry["status"])
        )
        lines.append(f"| {key} | {entry['status']} | {detail} |")
    lines.extend(
        [
            "",
            "## Task checks",
            "",
            "| Task | Cases | Passed | Status |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for task, entry in ledger["task_checks"].items():
        lines.append(
            f"| {task} | {entry['cases']} | {entry['passed']} | "
            f"{'ok' if entry['ok'] else entry['label']} |"
        )
    lines.extend(
        [
            "",
            "## Measured benchmark entries",
            "",
            "| Quant | Tier | p95 (ms) | Tok/s | Peak RSS (MiB) | Report |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for entry in ledger["benchmarks"]["measured"]:
        rss = entry["peak_rss_bytes"]
        lines.append(
            f"| {entry['quant']} | {entry['tier']} | {entry['p95_latency_ms']} | "
            f"{entry['tokens_per_second']} | {round(rss / 1024**2) if rss else ''} | "
            f"`{Path(entry['report']).name}` |"
        )
    if not ledger["benchmarks"]["measured"]:
        lines.append("| - | - | - | - | - | no measured entries |")
    lines.extend(["", "## Unmeasured placeholders", ""])
    if ledger["unmeasured"]:
        lines.extend(f"- `{item['row']}`: {item['label']}" for item in ledger["unmeasured"])
    else:
        lines.append("- none")
    lines.extend(
        [
            "",
            (
                f"Measured: {summary['measured_benchmarks']} | Mock reports: "
                f"{summary['mock_reports']} | Unlabelled reports: {summary['unlabelled_reports']} | "
                f"Unmeasured labels: {summary['unmeasured_labels']}"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def write_ledger(ledger: dict, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / JSON_NAME
    md_path = output_dir / MD_NAME
    json_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(ledger), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Consolidate artifacts, task checks and benchmarks into a ledger."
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

    ledger = build_ledger(
        args.model_dir, args.benchmarks_dir, quants, tasks, mock=args.mock
    )
    summary = ledger["summary"]
    print(
        f"{summary['artifacts_verified']}/{summary['artifacts_total']} artifacts verified | "
        f"{summary['tasks_ok']}/{summary['tasks_total']} task checks ok | "
        f"{summary['measured_benchmarks']} measured benchmark(s), "
        f"{summary['unmeasured_labels']} unmeasured label(s)"
    )
    for item in ledger["unmeasured"][:5]:
        print(f"  {item['row']}: {item['label']}")
    print("ledger ready" if ledger["ok"] else "ledger NOT ready")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    paths = write_ledger(ledger, args.output_dir)
    print(f"ledger: {paths['json']}, {paths['markdown']}")
    return 0 if ledger["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
