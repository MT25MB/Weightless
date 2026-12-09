#!/usr/bin/env python3
"""Verify that documented benchmark numbers trace to measured reports.

Sections:

* artifacts    - every requested Q8_0/Q4_K_M GGUF resolves, is non-empty and
                 gets a SHA-256; missing or mocked rows stay labelled
                 ``unmeasured``.
* gates        - the deterministic gatekeeper per task after think stripping
                 (mkdir allow-list, safe CLI, strict JSON, valid regex).
* traceability - every figure quoted in README.md or the site payload must
                 match a real measured (non-mock) benchmark report. A quoted
                 number with no report behind it is a failure.
* placeholders - reports keep explicit mock/measured labels, and unmeasured
                 baseline/candidate/hardware-tier rows never carry numbers.

Usage:
    python scripts/verify_quant_honesty.py --dry-run
    python scripts/verify_quant_honesty.py --mock
    python scripts/verify_quant_honesty.py --quants Q4_K_M --tasks cli_helper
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
from scripts.sync_bench_docs import figures_match, readme_figures
from scripts.sync_quant_audit import guardrail_rows
from scripts.verify_release_parity import (
    DEFAULT_BENCHMARKS_DIR,
    DEFAULT_MODEL_DIR,
    DEFAULT_SITE_DATA,
    TASKS,
    check_artifacts,
    check_benchmarks,
)
from weightless.router import QUANTS

DEFAULT_README = REPO_ROOT / "README.md"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-honesty-verify")
REPORT_NAME = "verify-quant-honesty.json"

MOCK_REPORTED: list[dict] = [
    {
        "report": "mock-q4.json",
        "quant": "Q4_K_M",
        "p95_latency_ms": 776.55,
        "tokens_per_second": 58.62,
        "peak_rss_mib": 206,
    },
    {
        "report": "mock-q8.json",
        "quant": "Q8_0",
        "p95_latency_ms": 900.0,
        "tokens_per_second": 40.0,
        "peak_rss_mib": 300,
    },
]
MOCK_DOCUMENTED: list[dict] = [
    {
        "source": "mock README",
        "p95_latency_ms": 776.6,
        "tokens_per_second": 58.6,
        "peak_rss_mib": 206,
    },
    {
        "source": "mock site:tier1",
        "p95_latency_ms": 900.0,
        "tokens_per_second": 40.0,
        "peak_rss_mib": 300,
    },
]


def reported_figures(benchmarks_dir: Path) -> list[dict]:
    """Every figure in a measured (non-mock) report: tier rows and candidates."""
    figures: list[dict] = []
    if not benchmarks_dir.is_dir():
        return figures
    for path in sorted(benchmarks_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict) or payload.get("mock") is not False:
            continue
        quant = benchmark_quant(str(payload.get("model_path", "")))
        for row in payload.get("tiers") or []:
            if row.get("p95_latency_ms") is None or row.get("tokens_per_second") is None:
                continue
            rss = row.get("peak_rss_bytes")
            figures.append(
                {
                    "report": path.name,
                    "kind": "tier",
                    "quant": quant,
                    "p95_latency_ms": float(row["p95_latency_ms"]),
                    "tokens_per_second": float(row["tokens_per_second"]),
                    "peak_rss_mib": round(rss / 1024**2) if rss else None,
                }
            )
        for row in payload.get("candidates") or []:
            if row.get("p95_latency_ms") is None or row.get("tokens_per_second") is None:
                continue
            rss = row.get("peak_rss_bytes")
            figures.append(
                {
                    "report": path.name,
                    "kind": "candidate",
                    "quant": row.get("quant") or row.get("name"),
                    "p95_latency_ms": float(row["p95_latency_ms"]),
                    "tokens_per_second": float(row["tokens_per_second"]),
                    "peak_rss_mib": round(rss / 1024**2) if rss else None,
                }
            )
    return figures


def documented_figures(readme: Path, site_data: Path) -> list[dict]:
    """Every figure the docs quote: the README sentence and measured site rows."""
    figures: list[dict] = []
    if readme.is_file():
        values = readme_figures(readme.read_text(encoding="utf-8"))
        if values is not None:
            figures.append({"source": "README.md", **values})
    if site_data.is_file():
        payload = json.loads(site_data.read_text(encoding="utf-8-sig"))
        for row in (payload.get("tiers") or []) + (payload.get("candidates") or []):
            if not row.get("measured"):
                continue
            if row.get("p95_latency_ms") is None or row.get("tokens_per_second") is None:
                continue
            rss = row.get("peak_rss_bytes")
            name = row.get("tier") or row.get("name") or "unnamed"
            figures.append(
                {
                    "source": f"site:{name}",
                    "p95_latency_ms": float(row["p95_latency_ms"]),
                    "tokens_per_second": float(row["tokens_per_second"]),
                    "peak_rss_mib": round(rss / 1024**2) if rss else None,
                }
            )
    return figures


def figures_trace(documented: dict, reported: dict) -> bool:
    """Docs round their numbers, so compare within a tenth where both have RSS."""
    if documented["peak_rss_mib"] is not None and reported["peak_rss_mib"] is not None:
        return figures_match(documented, reported)
    return (
        abs(documented["p95_latency_ms"] - reported["p95_latency_ms"]) <= 0.1
        and abs(documented["tokens_per_second"] - reported["tokens_per_second"]) <= 0.1
    )


def traceability(documented: list[dict], reported: list[dict]) -> dict:
    """Each documented figure must match at least one measured report."""
    rows = []
    for item in documented:
        matches = [entry["report"] for entry in reported if figures_trace(item, entry)]
        rows.append(
            {
                "source": item["source"],
                "figures": {
                    key: item[key]
                    for key in ("p95_latency_ms", "tokens_per_second", "peak_rss_mib")
                },
                "traced": bool(matches),
                "matched_reports": matches,
            }
        )
    problems = [f"{row['source']}: no measured report matches {row['figures']}" for row in rows if not row["traced"]]
    return {
        "documented": len(rows),
        "traced": sum(1 for row in rows if row["traced"]),
        "untraceable": sum(1 for row in rows if not row["traced"]),
        "rows": rows,
        "problems": problems,
        "ok": not problems,
    }


def verify(
    model_dir: Path, benchmarks_dir: Path, readme: Path, site_data: Path,
    quants: list[str], tasks: list[str], *, mock: bool,
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    gates = guardrail_rows(tasks)
    if mock:
        documented = list(MOCK_DOCUMENTED)
        reported = list(MOCK_REPORTED)
    else:
        documented = documented_figures(readme, site_data)
        reported = reported_figures(benchmarks_dir)
    traced = traceability(documented, reported)
    placeholders = check_benchmarks(benchmarks_dir, site_data, mock=mock)
    ok = artifacts["ok"] and all(entry["ok"] for entry in gates.values()) and traced["ok"] and placeholders["ok"]
    return {
        "schema_version": 1,
        "generated_by": "scripts/verify_quant_honesty.py",
        "mock": mock,
        "artifacts": artifacts,
        "gates": gates,
        "traceability": traced,
        "placeholders": placeholders,
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify documented benchmark numbers trace to measured reports."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--readme", type=Path, default=DEFAULT_README)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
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

    if args.dry_run:
        print("[dry-run] no checks run, no files written")
        print(f"artifacts: {','.join(quants)} for {','.join(tasks)} under {args.model_dir}")
        print(f"gates: deterministic gate self-check for {','.join(tasks)}")
        print(f"traceability: figures in {args.readme} and {args.site_data} vs {args.benchmarks_dir}")
        print(f"placeholders: label and placeholder audit of {args.benchmarks_dir}")
        return 0

    summary = verify(
        args.model_dir, args.benchmarks_dir, args.readme, args.site_data,
        quants, tasks, mock=args.mock,
    )
    artifacts = summary["artifacts"]
    verified = sum(
        1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
    )
    print(
        f"artifacts    {verified}/{len(artifacts['artifacts'])} verified"
        + (" [mock]" if artifacts["mock"] else "")
    )
    for task, entry in summary["gates"].items():
        print(f"gate:{task:<13} {entry['passed']}/{entry['cases']} cases behave")
    traced = summary["traceability"]
    print(
        f"traceability {traced['traced']}/{traced['documented']} documented figure(s) trace "
        f"to a measured report"
    )
    for problem in traced["problems"]:
        print(f"UNTRACED {problem}")
    placeholders = summary["placeholders"]
    print(
        f"placeholders {placeholders['reports']} report(s), "
        f"{len(placeholders['warnings'])} warning(s), "
        f"{len(placeholders['problems'])} problem(s)"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    print("honesty verified" if summary["ok"] else "honesty verification FAILED")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
