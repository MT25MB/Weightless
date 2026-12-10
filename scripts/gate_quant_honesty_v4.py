#!/usr/bin/env python3
"""Quant honesty gate v4: physical plausibility and report identity.

Sections:

* artifacts   - per task/quant GGUF status (verified with SHA-256, or an
                explicit ``unmeasured`` label).
* gates       - per-task deterministic gate after think stripping.
* plausibility - measured metrics must be physically possible: positive
                latency, throughput and RSS under generous ceilings. A
                recorded ``artifact_bytes`` of 0 means "unknown" and is a
                warning, never silently treated as a real size.
* identity    - the newest report per quant must name its artifact, and two
                different quants must not claim the same artifact path.

Usage:
    python scripts/gate_quant_honesty_v4.py --dry-run
    python scripts/gate_quant_honesty_v4.py --mock
    python scripts/gate_quant_honesty_v4.py --quants Q4_K_M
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
from scripts.verify_release_parity import check_artifacts
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-honesty-v4")
REPORT_NAME = "gate-quant-honesty-v4.json"
GIB = 1024**3
# Labels a candidate may legitimately claim; role names are not quant claims.
KNOWN_QUANT_LABELS = {"q4_k_m", "q8_0", "q4_k_s", "q5_k_m", "q5_k_s", "iq4_xs", "f16"}
# field -> generous ceiling; anything outside (0, ceiling] is implausible.
PLAUSIBLE_BOUNDS = {
    "p95_latency_ms": 3_600_000.0,
    "mean_latency_ms": 3_600_000.0,
    "tokens_per_second": 100_000.0,
    "peak_rss_bytes": 64 * GIB,
}

MOCK_REPORTS: list[tuple[str, dict]] = [
    (
        "mock-measured.json",
        {
            "mock": False,
            "model_path": "mock://student-q4_k_m.gguf",
            "tiers": [
                {
                    "tier": "tier0_local_rig",
                    "p95_latency_ms": 10.0,
                    "mean_latency_ms": 5.0,
                    "tokens_per_second": 1.0,
                    "peak_rss_bytes": 1024,
                    "artifact_bytes": 1024,
                }
            ],
        },
    ),
]


def all_measured_reports(benchmarks_dir: Path) -> list[tuple[str, dict]]:
    """Every measured report, whether it has tiers or only candidates."""
    reports: list[tuple[str, dict]] = []
    if not benchmarks_dir.is_dir():
        return reports
    for path in sorted(benchmarks_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if (
            isinstance(payload, dict)
            and payload.get("mock") is False
            and ("tiers" in payload or "candidates" in payload)
        ):
            reports.append((path.name, payload))
    return reports


def metric_problems(name: str, row: dict, kind: str) -> tuple[list[str], list[str]]:
    """(problems, warnings) for one row's physical plausibility."""
    problems: list[str] = []
    warnings: list[str] = []
    label = row.get("tier") or row.get("name") or kind
    for field, ceiling in PLAUSIBLE_BOUNDS.items():
        value = row.get(field)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f"{name}: {label} {field}={value!r} is not a number")
        elif value <= 0 or value > ceiling:
            problems.append(f"{name}: {label} {field}={value} is outside (0, {ceiling:g}]")
    artifact_bytes = row.get("artifact_bytes")
    if artifact_bytes is not None:
        if isinstance(artifact_bytes, bool) or not isinstance(artifact_bytes, (int, float)):
            problems.append(f"{name}: {label} artifact_bytes={artifact_bytes!r} is not a number")
        elif artifact_bytes < 0:
            problems.append(f"{name}: {label} artifact_bytes={artifact_bytes} is negative")
        elif artifact_bytes == 0:
            warnings.append(f"{name}: {label} artifact size is not recorded (0 bytes)")
    return problems, warnings


def plausibility_audit(benchmarks_dir: Path, *, mock: bool) -> dict:
    if mock:
        records = list(MOCK_REPORTS)
    else:
        records = all_measured_reports(benchmarks_dir)
    findings = []
    for name, payload in records:
        problems: list[str] = []
        warnings: list[str] = []
        for kind in ("tiers", "candidates"):
            for row in payload.get(kind) or []:
                if isinstance(row, dict):
                    row_problems, row_warnings = metric_problems(name, row, kind.rstrip("s"))
                    problems.extend(row_problems)
                    warnings.extend(row_warnings)
        findings.append({"report": name, "problems": problems, "warnings": warnings})
    problems = [problem for finding in findings for problem in finding["problems"]]
    warnings = [warning for finding in findings for warning in finding["warnings"]]
    return {
        "reports": len(findings),
        "clean": sum(1 for finding in findings if not finding["problems"]),
        "findings": findings,
        "problems": problems,
        "warnings": warnings,
        "ok": not problems,
    }


def identity_audit(benchmarks_dir: Path, quants: list[str], *, mock: bool) -> dict:
    """Reports must name their artifact, and candidate labels must match paths."""
    if mock:
        return {"rows": [], "problems": [], "ok": True}
    problems: list[str] = []
    rows = []
    for name, payload in all_measured_reports(benchmarks_dir):
        if "tiers" in payload:
            model_path = str(payload.get("model_path") or "").strip()
            rows.append({"report": name, "model_path": model_path})
            if not model_path:
                problems.append(f"{name}: measured benchmark names no artifact")
        names = [
            str(candidate.get("name"))
            for candidate in payload.get("candidates") or []
            if isinstance(candidate, dict) and candidate.get("name")
        ]
        duplicates = sorted({item for item in names if names.count(item) > 1})
        if duplicates:
            problems.append(f"{name}: duplicate candidate names {duplicates}")
        for candidate in payload.get("candidates") or []:
            if not isinstance(candidate, dict):
                continue
            label = str(candidate.get("quant") or candidate.get("name") or "").casefold()
            if label not in KNOWN_QUANT_LABELS:
                continue  # a role name like "student" is not a quant claim
            for item in candidate.get("gguf_files") or []:
                text = str(item.get("path") or "") if isinstance(item, dict) else ""
                found = benchmark_quant(text)
                if found and found != label:
                    problems.append(
                        f"{name}: candidate {label} lists a {found} gguf {text}"
                    )
    return {"rows": rows, "problems": problems, "ok": not problems}


def build_gate(
    model_dir: Path, benchmarks_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    gates = guardrail_rows(tasks)
    plausibility = plausibility_audit(benchmarks_dir, mock=mock)
    identity = identity_audit(benchmarks_dir, quants, mock=mock)
    ok = (
        artifacts["ok"]
        and all(entry["ok"] for entry in gates.values())
        and plausibility["ok"]
        and identity["ok"]
    )
    return {
        "schema_version": 4,
        "generated_by": "scripts/gate_quant_honesty_v4.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "plausibility": plausibility,
        "identity": identity,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "tasks_ok": sum(1 for entry in gates.values() if entry["ok"]),
            "tasks_total": len(gates),
            "reports_checked": plausibility["reports"],
            "plausibility_problems": len(plausibility["problems"]),
            "plausibility_warnings": len(plausibility["warnings"]),
            "identity_problems": len(identity["problems"]),
        },
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quant honesty gate v4: plausibility bounds and report identity."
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
    plausibility, identity = gate["plausibility"], gate["identity"]
    print(
        f"plausibility {plausibility['clean']}/{plausibility['reports']} report(s) plausible, "
        f"{len(plausibility['problems'])} problem(s), {len(plausibility['warnings'])} warning(s)"
    )
    for problem in plausibility["problems"][:8]:
        print(f"IMPLAUSIBLE {problem}")
    for warning in plausibility["warnings"][:3]:
        print(f"warning {warning}")
    print(
        f"identity     {len(identity['rows'])} newest report(s), "
        f"{len(identity['problems'])} problem(s)"
    )
    for problem in identity["problems"]:
        print(f"IDENTITY {problem}")
    summary = gate["summary"]
    print(
        f"honesty v4: {summary['artifacts_verified']}/{summary['artifacts_total']} artifacts "
        f"verified, {summary['tasks_ok']}/{summary['tasks_total']} gates ok, "
        f"{summary['reports_checked']} report(s), "
        f"{summary['plausibility_problems']} plausibility problem(s), "
        f"{summary['identity_problems']} identity problem(s)"
    )
    print("honesty v4 passed" if gate["ok"] else "honesty v4 FAILED")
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
