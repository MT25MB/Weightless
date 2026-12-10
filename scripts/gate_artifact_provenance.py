#!/usr/bin/env python3
"""Artifact provenance and quantization parity gate.

For every requested task/quant GGUF it records the resolved path, size and
SHA-256, verifies the GGUF header (magic + format version), and notes which
task/quant keys share the same file (the multi-task artifact is expected to
be shared). Quantization parity is then checked per task: the Q4_K_M file
must be smaller than the Q8_0 file - if it is not, the "quantized" artifact
is not actually smaller and the parity row fails. Missing or mocked rows keep
explicit ``unmeasured`` labels.

Usage:
    python scripts/gate_artifact_provenance.py --dry-run
    python scripts/gate_artifact_provenance.py --mock
    python scripts/gate_artifact_provenance.py --quants Q8_0,Q4_K_M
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

from scripts.gate_release_artifacts import read_gguf_header
from scripts.verify_release_parity import check_artifacts
from weightless.router import QUANTS

TASKS = ("cli_helper", "json_formatter", "regex_builder")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\artifact-provenance")
REPORT_NAME = "artifact-provenance.json"


def provenance(artifacts: dict) -> dict:
    """Header per distinct path, and which keys share each file."""
    shared: dict[str, list[str]] = {}
    for key, entry in artifacts.items():
        if entry.get("path"):
            shared.setdefault(entry["path"], []).append(key)
    rows = []
    problems = []
    for path, keys in sorted(shared.items()):
        try:
            header = read_gguf_header(Path(path))
        except (OSError, ValueError) as exc:
            header = None
            problems.append(f"{path}: {exc}")
        rows.append({"path": path, "header": header, "shared_by": sorted(keys)})
    return {"rows": rows, "problems": problems, "ok": not problems}


def quant_parity(artifacts: dict, tasks: list[str], quants: list[str]) -> dict:
    """Q4_K_M must be smaller than Q8_0 for a task measured under both."""
    rows = []
    problems = []
    if "Q8_0" not in quants or "Q4_K_M" not in quants:
        return {
            "rows": [],
            "problems": [],
            "ok": True,
            "label": "unmeasured: parity needs both Q8_0 and Q4_K_M",
        }
    for task in tasks:
        q8 = (artifacts.get(f"{task}:Q8_0") or {}).get("bytes")
        q4 = (artifacts.get(f"{task}:Q4_K_M") or {}).get("bytes")
        if not q8 or not q4:
            rows.append(
                {
                    "task": task,
                    "q8_bytes": q8,
                    "q4_bytes": q4,
                    "ratio": None,
                    "status": "unmeasured",
                    "label": f"unmeasured: {task} lacks a sized Q8_0 or Q4_K_M artifact",
                }
            )
            continue
        ratio = round(q4 / q8, 3)
        ok = q4 < q8
        rows.append(
            {
                "task": task,
                "q8_bytes": q8,
                "q4_bytes": q4,
                "ratio": ratio,
                "status": "parity" if ok else "not_smaller",
                "label": None if ok else f"unmeasured: Q4_K_M is not smaller than Q8_0 for {task}",
            }
        )
        if not ok:
            problems.append(
                f"{task}: Q4_K_M ({q4} B) is not smaller than Q8_0 ({q8} B)"
            )
    return {"rows": rows, "problems": problems, "ok": not problems}


def build_gate(
    model_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    provenance_report = provenance(artifacts["artifacts"]) if not mock else {
        "rows": [], "problems": [], "ok": True,
        "label": "unmeasured: headers not read in mock mode",
    }
    parity = quant_parity(artifacts["artifacts"], tasks, quants)
    unmeasured = [
        {"row": key, "label": entry["label"]}
        for key, entry in artifacts["artifacts"].items()
        if entry.get("label")
    ]
    unmeasured.extend(
        {"row": f"parity:{row['task']}", "label": row["label"]}
        for row in parity["rows"]
        if row["label"]
    )
    ok = artifacts["ok"] and provenance_report["ok"] and parity["ok"]
    parity_rows = parity.get("rows")
    parity_problems = parity.get("problems")
    provenance_rows = provenance_report.get("rows")
    return {
        "schema_version": 1,
        "generated_by": "scripts/gate_artifact_provenance.py",
        "mock": mock,
        "quants": quants,
        "tasks": tasks,
        "artifacts": artifacts["artifacts"],
        "provenance": provenance_report,
        "parity": parity,
        "unmeasured": unmeasured,
        "summary": {
            "artifacts_verified": sum(
                1 for entry in artifacts["artifacts"].values() if entry["status"] == "verified"
            ),
            "artifacts_total": len(artifacts["artifacts"]),
            "distinct_files": len(provenance_rows) if isinstance(provenance_rows, list) else 0,
            "parity_rows": len(parity_rows) if isinstance(parity_rows, list) else 0,
            "parity_failures": len(parity_problems) if isinstance(parity_problems, list) else 0,
            "unmeasured_labels": len(unmeasured),
        },
        "ok": ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Artifact provenance and quantization parity gate."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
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

    gate = build_gate(args.model_dir, quants, tasks, mock=args.mock)
    provenance_report = gate["provenance"]
    parity = gate["parity"]
    print(
        f"provenance   {len(provenance_report['rows'])} distinct file(s), "
        f"{len(provenance_report['problems'])} problem(s)"
        + (f" [{provenance_report['label']}]" if provenance_report.get("label") else "")
    )
    for row in parity["rows"]:
        print(
            f"parity {row['task']:<15} q8={row['q8_bytes']} q4={row['q4_bytes']} "
            f"ratio={row['ratio']} status={row['status']}"
        )
    for item in gate["unmeasured"][:5]:
        print(f"  {item['row']}: {item['label']}")
    summary = gate["summary"]
    print(
        f"artifact provenance: {summary['artifacts_verified']}/{summary['artifacts_total']} "
        f"artifacts verified, {summary['distinct_files']} distinct file(s), "
        f"{summary['parity_failures']} parity failure(s)"
    )
    print("provenance verified" if gate["ok"] else "provenance FAILED")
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
