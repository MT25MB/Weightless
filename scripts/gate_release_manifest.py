#!/usr/bin/env python3
"""Build and validate a release manifest.

The manifest records:

* artifacts   - per task/quant GGUF status: verified (bytes + SHA-256) or an
                explicit ``unmeasured`` label when missing or mocked.
* gates       - per-task deterministic gate outcome after think stripping
                (mkdir allow-list, safe CLI, strict JSON, valid regex).
* benchmarks  - measured (non-mock) entries per quant, plus mock-only and
                unlabelled reports; unmeasured rows never carry numbers.
* unmeasured  - every placeholder row with its label.

It is then validated against itself: verified rows need real checksums,
unmeasured rows must have no numbers, measured benchmark entries need their
figures, summary counts must match the rows, and ``ok`` must agree with the
sections. A manifest that lies about itself fails the gate.

Usage:
    python scripts/gate_release_manifest.py --dry-run
    python scripts/gate_release_manifest.py --mock
    python scripts/gate_release_manifest.py --quants Q4_K_M --tasks cli_helper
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
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\release-manifest")
MANIFEST_NAME = "release-manifest.json"
SCHEMA_VERSION = 1


def build_manifest(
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
    ok = (
        artifacts["ok"]
        and all(entry["ok"] for entry in gates.values())
        and not benchmarks["placeholder_problems"]
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "scripts/gate_release_manifest.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "gates": gates,
        "benchmarks": benchmarks,
        "unmeasured": unmeasured,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "tasks_ok": sum(1 for entry in gates.values() if entry["ok"]),
            "tasks_total": len(gates),
            "measured_benchmarks": len(benchmarks["measured"]),
            "unmeasured_labels": len(unmeasured),
        },
        "ok": ok,
    }


def validate_manifest(manifest: dict) -> list[str]:
    """Internal consistency: a manifest must not lie about itself."""
    problems: list[str] = []
    if manifest.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version must be {SCHEMA_VERSION}")
    artifacts = manifest.get("artifacts") or {}
    for key, entry in artifacts.items():
        status = entry.get("status")
        if status == "verified":
            if not entry.get("bytes"):
                problems.append(f"{key}: verified without a byte size")
            if len(str(entry.get("sha256") or "")) != 64:
                problems.append(f"{key}: verified without a SHA-256")
        elif status in {"missing", "mock"}:
            if not str(entry.get("label", "")).startswith("unmeasured:"):
                problems.append(f"{key}: unmeasured row without a label")
            if entry.get("bytes") is not None or entry.get("sha256"):
                problems.append(f"{key}: unmeasured row carries numbers")
        else:
            problems.append(f"{key}: unknown status {status!r}")
    for entry in (manifest.get("benchmarks") or {}).get("measured", []):
        if entry.get("p95_latency_ms") is None or entry.get("tokens_per_second") is None:
            problems.append(f"benchmark {entry.get('report')}: measured without figures")
    for item in manifest.get("unmeasured") or []:
        if not str(item.get("label", "")).startswith("unmeasured:"):
            problems.append(f"unmeasured entry {item.get('row')}: label does not start with 'unmeasured:'")
    summary = manifest.get("summary") or {}
    gates = manifest.get("gates") or {}
    benchmarks = manifest.get("benchmarks") or {}
    expected = {
        "artifacts_verified": sum(1 for entry in artifacts.values() if entry["status"] == "verified"),
        "artifacts_total": len(artifacts),
        "tasks_ok": sum(1 for entry in gates.values() if entry["ok"]),
        "tasks_total": len(gates),
        "measured_benchmarks": len(benchmarks.get("measured", [])),
        "unmeasured_labels": len(manifest.get("unmeasured") or []),
    }
    for name, value in expected.items():
        if summary.get(name) != value:
            problems.append(f"summary {name}: recorded {summary.get(name)}, rows say {value}")
    expected_ok = (
        all(entry["status"] in {"verified", "mock"} for entry in artifacts.values())
        and all(entry["ok"] for entry in gates.values())
        and not benchmarks.get("placeholder_problems")
    )
    if manifest.get("ok") != expected_ok:
        problems.append(f"ok flag: recorded {manifest.get('ok')}, sections say {expected_ok}")
    return problems


def read_manifest(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and validate a release manifest."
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

    manifest = build_manifest(
        args.model_dir, args.benchmarks_dir, quants, tasks, mock=args.mock
    )
    problems = validate_manifest(manifest)
    manifest["validation"] = {"problems": problems, "ok": not problems}
    summary = manifest["summary"]
    print(
        f"{summary['artifacts_verified']}/{summary['artifacts_total']} artifacts verified | "
        f"{summary['tasks_ok']}/{summary['tasks_total']} gates ok | "
        f"{summary['measured_benchmarks']} measured benchmark(s), "
        f"{summary['unmeasured_labels']} unmeasured label(s)"
    )
    for item in manifest["unmeasured"][:5]:
        print(f"  {item['row']}: {item['label']}")
    for problem in problems:
        print(f"INVALID {problem}")
    print(
        "manifest valid" if manifest["ok"] and not problems else "manifest NOT valid"
    )
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / MANIFEST_NAME
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"manifest: {out}")
    return 0 if manifest["ok"] and not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
