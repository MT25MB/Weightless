#!/usr/bin/env python3
"""Artifact and benchmark honesty gate with attribution checks.

Sections:

* artifacts   - each requested Q8_0/Q4_K_M GGUF resolves, is non-empty and
                gets a SHA-256; missing or mocked rows stay labelled
                ``unmeasured``.
* gates       - per-task deterministic gate after think stripping (mkdir
                allow-list, safe CLI, strict JSON, valid regex).
* attribution - the newest measured report per quant records the artifact
                size it ran on. That size must belong to the quant the report
                labels: a size matching another quant's GGUF means the
                benchmark is mislabelled, and a size matching nothing local is
                reported too. Older reports are counted as historical, not
                judged.
* placeholders - reports keep explicit mock/measured labels, and unmeasured
                rows never carry numbers.

Usage:
    python scripts/gate_artifact_honesty.py --dry-run
    python scripts/gate_artifact_honesty.py --mock
    python scripts/gate_artifact_honesty.py --quants Q4_K_M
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
from scripts.sync_quant_audit import guardrail_rows
from scripts.verify_release_parity import (
    DEFAULT_BENCHMARKS_DIR,
    DEFAULT_MODEL_DIR,
    TASKS,
    check_artifacts,
    check_benchmarks,
)
from weightless.router import QUANTS

DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\artifact-honesty")
REPORT_NAME = "artifact-honesty.json"
CANONICAL_QUANT = {"q8_0": "Q8_0", "q4_k_m": "Q4_K_M"}


def disk_sizes(artifacts: dict) -> dict[str, set[int]]:
    """Quant -> local GGUF byte sizes."""
    sizes: dict[str, set[int]] = {}
    for key, entry in artifacts.items():
        if entry.get("bytes"):
            sizes.setdefault(key.rsplit(":", 1)[1], set()).add(int(entry["bytes"]))
    return sizes


def measured_reports(benchmarks_dir: Path) -> list[dict]:
    """Every measured (non-mock) report with its quant label and artifact size."""
    reports: list[dict] = []
    if not benchmarks_dir.is_dir():
        return reports
    for path in sorted(benchmarks_dir.rglob("*.json")):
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
        tier = payload["tiers"][0]
        label = benchmark_quant(str(payload.get("model_path", "")))
        reports.append(
            {
                "path": path,
                "quant": CANONICAL_QUANT.get(label or "", label),
                "artifact_bytes": tier.get("artifact_bytes"),
                "mtime": path.stat().st_mtime,
            }
        )
    return reports


def attribution_rows(benchmarks_dir: Path, artifacts: dict, quants: list[str]) -> dict:
    """The newest report per quant must describe that quant's artifact."""
    sizes = disk_sizes(artifacts)
    reports = measured_reports(benchmarks_dir)
    newest: dict[str, dict] = {}
    for report in reports:
        quant = report["quant"]
        if quant is None or quant not in quants:
            continue
        if quant not in newest or report["mtime"] > newest[quant]["mtime"]:
            newest[quant] = report
    rows = []
    problems = []
    for quant in sorted(newest):
        report = newest[quant]
        value = report["artifact_bytes"]
        if value is None:
            rows.append(
                {
                    "quant": quant,
                    "report": report["path"].name,
                    "status": "unmeasured",
                    "label": "unmeasured: report records no artifact_bytes",
                }
            )
            continue
        matching = sorted(name for name, values in sizes.items() if int(value) in values)
        if not matching:
            status, detail = "unknown_size", f"{value} B matches no local artifact"
        elif quant in matching:
            status, detail = "match", None
        else:
            status, detail = "mislabelled", f"labelled {quant} but {value} B is {matching}"
        rows.append(
            {
                "quant": quant,
                "report": report["path"].name,
                "status": status,
                "label": None if status == "match" else f"unmeasured: {detail}",
                "detail": detail,
            }
        )
        if detail:
            problems.append(f"{report['path'].name}: {detail}")
    return {
        "checked": len(newest),
        "historical": len(reports) - len(newest),
        "rows": rows,
        "problems": problems,
        "ok": not problems,
    }


def mock_attribution() -> dict:
    return {
        "checked": 0,
        "historical": 0,
        "rows": [],
        "problems": [],
        "ok": True,
        "label": "unmeasured: attribution not checked in mock mode",
    }


def gate(args: argparse.Namespace) -> dict:
    artifacts = check_artifacts(args.model_dir, args.quants, args.tasks, mock=args.mock)
    gates = guardrail_rows(args.tasks)
    attribution = (
        mock_attribution()
        if args.mock
        else attribution_rows(args.benchmarks_dir, artifacts["artifacts"], args.quants)
    )
    placeholders = check_benchmarks(args.benchmarks_dir, args.site_data, mock=args.mock)
    ok = (
        artifacts["ok"]
        and all(entry["ok"] for entry in gates.values())
        and attribution["ok"]
        and placeholders["ok"]
    )
    return {
        "schema_version": 1,
        "generated_by": "scripts/gate_artifact_honesty.py",
        "mock": args.mock,
        "artifacts": artifacts,
        "gates": gates,
        "attribution": attribution,
        "placeholders": placeholders,
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Artifact and benchmark honesty gate with attribution checks."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--site-data", type=Path, default=REPO_ROOT / "docs" / "data" / "benchmarks.json")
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
    args.quants = quants
    args.tasks = tasks

    if args.dry_run:
        print("[dry-run] no checks run, no files written")
        print(f"artifacts: {','.join(quants)} for {','.join(tasks)} under {args.model_dir}")
        print(f"gates: deterministic gate self-check for {','.join(tasks)}")
        print(f"attribution: newest measured report per quant vs local GGUF sizes in {args.benchmarks_dir}")
        print(f"placeholders: label and placeholder audit of {args.benchmarks_dir}")
        return 0

    summary = gate(args)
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
    attribution = summary["attribution"]
    print(
        f"attribution  {attribution['checked']} quant(s) checked, "
        f"{attribution['historical']} historical report(s), ok={attribution['ok']}"
        + (f" [{attribution['label']}]" if attribution.get("label") else "")
    )
    for problem in attribution["problems"]:
        print(f"MISLABELLED {problem}")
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
    print("honesty gate passed" if summary["ok"] else "honesty gate FAILED")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
