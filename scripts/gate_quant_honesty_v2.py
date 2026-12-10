#!/usr/bin/env python3
"""Quant honesty gate v2: record invariants, derived metrics and linkage.

Adds three things on top of the family's earlier gates:

* derived-metric consistency - every human-readable size must equal the
  formatting of its byte value (``artifact_human`` vs ``artifact_bytes``,
  ``peak_rss_human`` vs ``peak_rss_bytes``, ...);
* record invariants - ``passed`` agrees with its own gates, rates in [0, 1],
  p95 >= mean, counts <= total, no numbers on unmeasured rows (shared with
  scripts/verify_ledger_honesty.py);
* artifact linkage - the newest measured report per quant must reference a
  GGUF that still exists; when it does not, the row is explicitly labelled
  ``unmeasured`` instead of being silently dropped.

Usage:
    python scripts/gate_quant_honesty_v2.py --dry-run
    python scripts/gate_quant_honesty_v2.py --mock
    python scripts/gate_quant_honesty_v2.py --quants Q4_K_M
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
from scripts.export_quant import human_size
from scripts.sync_quant_audit import guardrail_rows
from scripts.verify_ledger_honesty import record_problems as base_record_problems
from scripts.verify_release_parity import check_artifacts
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-honesty-v2")
REPORT_NAME = "gate-quant-honesty-v2.json"
CANONICAL_QUANT = {"q8_0": "Q8_0", "q4_k_m": "Q4_K_M"}
HUMAN_PAIRS = (
    ("artifact_bytes", "artifact_human"),
    ("peak_rss_bytes", "peak_rss_human"),
    ("gguf_total_bytes", "gguf_total_human"),
)

MOCK_REPORTS: list[tuple[str, dict]] = [
    (
        "mock-measured.json",
        {
            "mock": False,
            "model_path": "mock://student-q4_k_m.gguf",
            "tiers": [
                {
                    "tier": "tier0_local_rig",
                    "passed": True,
                    "gates": {"latency": True},
                    "artifact_bytes": 1024,
                    "artifact_human": human_size(1024),
                    "peak_rss_bytes": 2048,
                    "peak_rss_human": human_size(2048),
                    "p95_latency_ms": 10.0,
                    "mean_latency_ms": 5.0,
                    "tokens_per_second": 1.0,
                }
            ],
        },
    ),
]


def derived_problems(row: dict) -> list[str]:
    """Human-readable sizes must match their byte values exactly."""
    problems = []
    for bytes_field, human_field in HUMAN_PAIRS:
        value, human = row.get(bytes_field), row.get(human_field)
        if isinstance(value, int) and isinstance(human, str):
            expected = human_size(value)
            if human != expected:
                problems.append(
                    f"{human_field}={human!r} does not match {value} bytes ({expected})"
                )
    return problems


def record_problems_v2(name: str, payload: dict) -> list[str]:
    problems = list(base_record_problems(name, payload))
    for kind in ("tiers", "candidates"):
        for row in payload.get(kind) or []:
            if not isinstance(row, dict):
                continue
            label = row.get("tier") or row.get("name") or kind
            problems.extend(
                f"{name}: {label} {problem}" for problem in derived_problems(row)
            )
    return problems


def newest_reports(benchmarks_dir: Path) -> dict[str, dict]:
    """The newest measured report per canonical quant."""
    newest: dict[str, dict] = {}
    if not benchmarks_dir.is_dir():
        return newest
    for path in sorted(benchmarks_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not (
            isinstance(payload, dict)
            and payload.get("tiers")
            and payload.get("mock") is False
        ):
            continue
        label = benchmark_quant(str(payload.get("model_path", "")))
        if label is None:
            continue
        quant = CANONICAL_QUANT.get(label, label)
        entry = {
            "report": path.name,
            "model_path": payload.get("model_path"),
            "mtime": path.stat().st_mtime,
        }
        if quant not in newest or entry["mtime"] > newest[quant]["mtime"]:
            newest[quant] = entry
    return newest


def artifact_linkage(benchmarks_dir: Path, quants: list[str], *, mock: bool) -> dict:
    """The newest report per quant must point at a GGUF that still exists."""
    if mock:
        return {
            "rows": [],
            "problems": [],
            "ok": True,
            "label": "unmeasured: linkage not checked in mock mode",
        }
    rows = []
    problems = []
    for quant, report in sorted(newest_reports(benchmarks_dir).items()):
        if quant not in quants:
            continue
        path = Path(str(report["model_path"]))
        if not path.is_absolute():
            rows.append(
                {
                    "quant": quant,
                    "report": report["report"],
                    "status": "relative",
                    "path": str(path),
                    "label": f"unmeasured: relative artifact path {report['model_path']}",
                }
            )
            continue
        if path.is_file():
            rows.append({"quant": quant, "report": report["report"], "status": "present", "path": str(path), "label": None})
        else:
            label = f"unmeasured: newest {quant} report references a missing artifact {report['model_path']}"
            rows.append({"quant": quant, "report": report["report"], "status": "missing", "path": str(path), "label": label})
            problems.append(label)
    return {"rows": rows, "problems": problems, "ok": not problems}


def build_gate(
    model_dir: Path, benchmarks_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    gates = guardrail_rows(tasks)
    if mock:
        reports = [{"report": name, "problems": record_problems_v2(name, payload)} for name, payload in MOCK_REPORTS]
    else:
        reports = []
        if benchmarks_dir.is_dir():
            for path in sorted(benchmarks_dir.rglob("*.json")):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8-sig"))
                except (OSError, ValueError):
                    continue
                if isinstance(payload, dict) and ("tiers" in payload or "candidates" in payload):
                    reports.append({"report": path.name, "problems": record_problems_v2(path.name, payload)})
    record_findings: list[str] = []
    for report in reports:
        name = str(report["report"])
        for problem in report["problems"]:
            record_findings.append(
                problem if problem.startswith(name) else f"{name}: {problem}"
            )
    linkage = artifact_linkage(benchmarks_dir, quants, mock=mock)
    ok = (
        artifacts["ok"]
        and all(entry["ok"] for entry in gates.values())
        and not record_findings
        and linkage["ok"]
    )
    return {
        "schema_version": 2,
        "generated_by": "scripts/gate_quant_honesty_v2.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "records": {
            "reports": len(reports),
            "clean": sum(1 for report in reports if not report["problems"]),
            "findings": reports,
            "problems": record_findings,
            "ok": not record_findings,
        },
        "linkage": linkage,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "tasks_ok": sum(1 for entry in gates.values() if entry["ok"]),
            "tasks_total": len(gates),
            "reports": len(reports),
            "record_problems": len(record_findings),
            "linkage_problems": len(linkage["problems"]),
        },
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quant honesty gate v2: invariants, derived metrics and linkage."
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

    gate = build_gate(
        args.model_dir, args.benchmarks_dir, quants, tasks, mock=args.mock
    )
    records = gate["records"]
    linkage = gate["linkage"]
    print(
        f"records      {records['clean']}/{records['reports']} report(s) clean, "
        f"{len(records['problems'])} finding(s)"
    )
    for problem in records["problems"][:8]:
        print(f"INCONSISTENT {problem}")
    print(
        f"linkage      {len(linkage['rows'])} newest report(s) checked, "
        f"{len(linkage['problems'])} missing artifact(s)"
        + (f" [{linkage.get('label')}]" if linkage.get("label") else "")
    )
    for problem in linkage["problems"]:
        print(f"UNLINKED {problem}")
    summary = gate["summary"]
    print(
        f"honesty v2: {summary['artifacts_verified']}/{summary['artifacts_total']} artifacts "
        f"verified, {summary['tasks_ok']}/{summary['tasks_total']} gates ok, "
        f"{summary['reports']} report(s), {summary['record_problems']} record problem(s), "
        f"{summary['linkage_problems']} linkage problem(s)"
    )
    print("honesty v2 passed" if gate["ok"] else "honesty v2 FAILED")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if gate["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
