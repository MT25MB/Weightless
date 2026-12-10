#!/usr/bin/env python3
"""Quantization parity and honesty report.

Combines three views into one JSON + Markdown report:

* compression - per task, the Q8_0 and Q4_K_M artifact sizes, the Q4/Q8
                ratio and the percentage saved; a gap is labelled when a
                quant is missing.
* figures     - the newest measured benchmark per quant with p95, tokens/s
                and RSS, plus the cross-quant percentage deltas
                (informational: different artifacts are expected to differ).
* honesty     - mock-only reports and any unmeasured row carrying numbers.

Markdown is included so the report can be read without a JSON viewer.
``--mock`` needs no D: drive; ``--dry-run`` writes nothing.

Usage:
    python scripts/report_quant_parity.py --dry-run
    python scripts/report_quant_parity.py --mock
    python scripts/report_quant_parity.py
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

from scripts.check_quant_drift import newest_figures, quant_deltas
from scripts.gate_artifact_provenance import quant_parity
from scripts.publish_bench_ledger import collect_benchmarks
from scripts.verify_release_parity import check_artifacts
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-parity")
JSON_NAME = "quant-parity.json"
MD_NAME = "quant-parity.md"


def build_report(
    model_dir: Path, benchmarks_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    compression = quant_parity(artifacts["artifacts"], tasks, quants)
    figures = {} if mock else newest_figures(benchmarks_dir)
    ledger = collect_benchmarks(benchmarks_dir, quants, mock=mock)
    gaps = [row for row in compression.get("rows") or [] if row["status"] != "parity"]
    ok = not ledger["placeholder_problems"] and (mock or not gaps)
    return {
        "schema_version": 1,
        "generated_by": "scripts/report_quant_parity.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "compression": {
            "rows": compression.get("rows") or [],
            "problems": compression.get("problems") or [],
            "available": bool(compression.get("rows")),
            "label": compression.get("label"),
        },
        "benchmarks": {
            "figures": figures,
            "deltas": quant_deltas(figures, quants),
            "measured": {quant: len([e for e in ledger["measured"] if e["quant"] == quant]) for quant in quants},
            "mock_reports": ledger["mock_reports"],
            "placeholder_problems": ledger["placeholder_problems"],
            "unmeasured": {
                quant: f"unmeasured: no measured benchmark entry for {quant}"
                for quant in quants
                if quant not in figures
            },
        },
        "summary": {
            "tasks": len(tasks),
            "parity": sum(1 for row in compression.get("rows") or [] if row["status"] == "parity"),
            "gaps": len(gaps),
            "measured_quants": len(figures),
            "placeholder_problems": len(ledger["placeholder_problems"]),
        },
        "ok": ok,
    }


def render_markdown(report: dict) -> str:
    summary = report["summary"]
    lines = [
        "# Quant parity report",
        "",
        f"- Quants: {', '.join(report['quants'])}",
        f"- Tasks: {summary['tasks']}",
        f"- Task parity (both artifacts): {summary['parity']}/{summary['tasks']}",
        f"- Measured quants with benchmark figures: {summary['measured_quants']}",
        f"- Ready: {'yes' if report['ok'] else 'no'}",
        "",
        "## Artifact compression",
        "",
        "| Task | Q8_0 bytes | Q4_K_M bytes | Q4/Q8 | Status |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for row in report["compression"]["rows"]:
        lines.append(
            f"| {row['task']} | {row['q8_bytes']} | {row['q4_bytes']} | "
            f"{row['ratio']} | {row['status']} |"
        )
    if not report["compression"]["rows"]:
        lines.append(f"| - | - | - | - | {report['compression'].get('label') or 'no data'} |")
    lines.extend(
        [
            "",
            "## Benchmark figures",
            "",
            "| Quant | p95 (ms) | Tokens/s | Peak RSS (MiB) | Report |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for quant, entry in report["benchmarks"]["figures"].items():
        rss = entry.get("peak_rss_bytes")
        lines.append(
            f"| {quant} | {entry.get('p95_latency_ms')} | {entry.get('tokens_per_second')} | "
            f"{round(rss / 1024**2) if rss else ''} | `{entry.get('report')}` |"
        )
    for quant, label in report["benchmarks"]["unmeasured"].items():
        lines.append(f"| {quant} | - | - | - | {label} |")
    deltas = report["benchmarks"]["deltas"]
    if deltas.get("available"):
        lines.extend(
            [
                "",
                (
                    f"Q4_K_M vs Q8_0: p95 {deltas.get('p95_pct')}%, "
                    f"tokens/s {deltas.get('tokens_per_second_pct')}% (informational)."
                ),
            ]
        )
    if report["benchmarks"]["placeholder_problems"]:
        lines.extend(["", "## Honesty problems", ""])
        lines.extend(f"- {problem}" for problem in report["benchmarks"]["placeholder_problems"])
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quantization parity and honesty report."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="print the report without writing")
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

    report = build_report(args.model_dir, args.benchmarks_dir, quants, tasks, mock=args.mock)
    markdown = render_markdown(report)
    if args.dry_run:
        print(markdown)
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / JSON_NAME
    md_path = args.output_dir / MD_NAME
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    summary = report["summary"]
    print(
        f"quant parity: {summary['parity']}/{summary['tasks']} task(s) with both artifacts, "
        f"{summary['gaps']} gap(s), {summary['measured_quants']} measured quant(s), "
        f"{summary['placeholder_problems']} honesty problem(s)"
    )
    print(f"reports: {json_path}, {md_path}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
