#!/usr/bin/env python3
"""Site publish gate: payload check, tier/task coverage, verifiers, quality.

Sections:

* paths    - the model dir must route to D:.
* tasks    - every report entry naming a task must use a known task id
             (cli_helper_v1, json_formatter_v1, regex_builder_v1); a task with
             no reports at all is labelled unmeasured, never invented.
* tiers    - each of the four hardware tiers must be accounted for in the
             site payload: measured, or unmeasured with an explicit
             pending/status label and no numbers. An unmeasured row carrying
             metrics, or without any label, is a problem; an absent tier is
             labelled.
* verifiers - the deterministic gate battery, including think/fence stripping.
* site     - sync_site.py --check must pass (and publish on real runs).
* quality  - check_quality.py --skip-tests must pass.
* git      - weights/GGUFs stay excluded from Git.

Usage:
    python scripts/gate_site_publish.py --dry-run
    python scripts/gate_site_publish.py --mock
    python scripts/gate_site_publish.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import sync_quant_site_results as sqsr
from scripts.check_push_readiness import check_gates, check_git
from scripts.run_live_quant_build import drive_problems
from weightless.task_schema import load_task_config

TASK_IDS = tuple(
    sorted(
        load_task_config(path).task_id
        for path in (REPO_ROOT / "configs" / "tasks").glob("*.yaml")
    )
)
HARDWARE_TIERS = (
    "tier0_ryzen5900x_32gb_8gbvram",
    "tier0_local_rig",
    "tier1_constrained_cpu",
    "tier2_extreme_edge",
)
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.js"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\site-publish-gate")
REPORT_NAME = "site-publish-gate.json"
FIGURE_FIELDS = ("p95_latency_ms", "tokens_per_second", "peak_rss_bytes")

MOCK_SITE: dict = {
    "tiers": [
        {"tier": "tier0_local_rig", "measured": True, "p95_latency_ms": 1.0, "tokens_per_second": 1.0, "peak_rss_bytes": 1024},
        {"tier": "tier1_constrained_cpu", "measured": False, "status": "pending hardware"},
        {"tier": "tier2_extreme_edge", "measured": False, "status": "awaiting device"},
    ],
    "candidates": [{"name": "q4_k_m", "measured": False, "status": "awaiting rerun"}],
    "baselines": [],
}


def load_js_payload(path: Path) -> dict | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8-sig")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def report_task_ids(benchmarks_dir: Path) -> dict:
    """Task ids named by any report, and any unknown ones."""
    counts = {task_id: 0 for task_id in TASK_IDS}
    unknown: list[str] = []
    reports = 0
    if benchmarks_dir.is_dir():
        for path in sorted(benchmarks_dir.rglob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            reports += 1
            named = set()
            for value in [payload.get("task_id")] + [
                row.get("task_id")
                for key in ("per_example", "results", "tiers", "candidates")
                for row in payload.get(key) or []
                if isinstance(row, dict)
            ]:
                if isinstance(value, str):
                    named.add(value)
            for task_id in named:
                if task_id in counts:
                    counts[task_id] += 1
                else:
                    unknown.append(f"{path.name}: {task_id}")
    labels = [
        {"row": f"task:{task_id}", "label": f"unmeasured: no report names {task_id}"}
        for task_id, count in counts.items()
        if count == 0
    ]
    return {
        "reports": reports,
        "counts": counts,
        "unknown": sorted(set(unknown)),
        "labels": labels,
        "ok": not unknown,
    }


def classify_tier(row: dict) -> str:
    metrics = [field for field in FIGURE_FIELDS if row.get(field) is not None]
    measured = row.get("measured")
    label = row.get("status") or row.get("label")
    if measured is True or (measured is None and metrics):
        return "measured"
    if metrics:
        return "unmeasured_with_metrics"
    if label or measured is False:
        return "labelled"
    return "unlabelled"


def tier_coverage(payload: dict | None) -> dict:
    """All four hardware tiers accounted for, never fabricated."""
    if payload is None:
        return {
            "ok": True,
            "label": "unmeasured: no site payload",
            "tiers": {
                tier: {"status": "absent", "label": "unmeasured: no site payload"}
                for tier in HARDWARE_TIERS
            },
            "problems": [],
        }
    by_name = {
        str(row.get("tier") or row.get("name")): row
        for kind in ("tiers", "baselines", "candidates")
        for row in payload.get(kind) or []
        if isinstance(row, dict)
    }
    tiers: dict = {}
    problems: list[str] = []
    for tier in HARDWARE_TIERS:
        row = by_name.get(tier)
        if row is None:
            tiers[tier] = {"status": "absent", "label": f"unmeasured: {tier} absent from the site payload"}
            continue
        status = classify_tier(row)
        tiers[tier] = {
            "status": status,
            "label": row.get("status") or row.get("label"),
            "metrics": [field for field in FIGURE_FIELDS if row.get(field) is not None],
        }
        if status in {"unlabelled", "unmeasured_with_metrics"}:
            problems.append(f"{tier}: {status}")
    return {"ok": not problems, "tiers": tiers, "problems": problems}


def build(args: argparse.Namespace, runner=subprocess.run) -> dict:
    payload = MOCK_SITE if args.mock else load_js_payload(args.site_data)
    gates = check_gates()
    stages = {
        "paths": {
            "ok": not (path_problems := drive_problems(args.model_dir)),
            "problems": path_problems,
        },
        "tasks": report_task_ids(args.benchmarks_dir) if not args.mock else {
            "reports": 0, "counts": {task_id: 1 for task_id in TASK_IDS},
            "unknown": [], "labels": [], "ok": True, "label": "mock: task ids assumed covered",
        },
        "tiers": tier_coverage(payload),
        "verifiers": {"ok": gates["ok"], "cases": len(gates["results"])},
        "site": sqsr.site_stage(args, runner),
        "quality": sqsr.quality_stage(runner),
        "git": {"ok": True, "skipped": "mock", "files": []} if args.mock else check_git(REPO_ROOT),
    }
    return {
        "schema_version": 1,
        "generated_by": "scripts/gate_site_publish.py",
        "mock": args.mock,
        "stages": stages,
        "ok": all(entry.get("ok") for entry in stages.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Site publish gate with tier and task coverage checks."
    )
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: needed")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        print("[dry-run] no checks run, no files written")
        print(f"site check: sync_site --check on {args.site_data}")
        print(f"tiers: {', '.join(HARDWARE_TIERS)}")
        print(f"tasks: {', '.join(TASK_IDS)} in {args.benchmarks_dir}")
        print("verifiers: deterministic gate battery; quality: check_quality --skip-tests")
        return 0

    report = build(args)
    for name, entry in report["stages"].items():
        marker = "PASS" if entry.get("ok") else "FAIL"
        if name == "tasks":
            detail = entry.get("label") or f"counts={entry['counts']} unknown={entry['unknown']}"
        elif name == "tiers":
            detail = entry.get("label") or "; ".join(
                f"{tier}={value['status']}" for tier, value in entry["tiers"].items()
            )
        elif name == "verifiers":
            detail = f"{entry['cases']} gate case(s), ok={entry['ok']}"
        elif name == "site":
            detail = ", ".join(f"{row['step']}={row['exit']}" for row in entry["rows"])
        elif name == "quality":
            detail = f"exit={entry.get('exit')}" if "exit" in entry else entry.get("problem")
        elif name == "paths":
            detail = entry["problems"] or "routed ok"
        else:
            detail = entry.get("skipped") or f"{len(entry.get('files') or [])} tracked weight file(s)"
        print(f"{marker}  {name:<10} {detail}")
    print("site publish gate passed" if report["ok"] else "site publish gate FAILED")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
