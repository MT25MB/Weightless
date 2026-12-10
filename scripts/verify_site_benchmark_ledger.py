#!/usr/bin/env python3
"""Verify the site benchmark ledger and sync it.

Stages:

* paths    - the model dir must route to D:.
* bench    - bench_targets across the four hardware tiers (labelled in --mock).
* profile  - profile_quants into the benchmarks dir (labelled in --mock).
* manifest - release metadata checksums: weights/GGUFs are EXCLUDED, never
             hashed.
* site_rows - every row of docs/data/benchmarks.js (tiers, baselines,
             candidates, artifacts) is classified:
               measured   - has figures, and some measured report supports them
               labelled   - unmeasured with an explicit pending/status label
                            and no numbers
               unlabelled - unmeasured without any label (a problem)
               unmeasured_with_metrics - unmeasured but carrying numbers (a problem)
               unsupported - measured figures no report contains (a problem)
* site     - sync_site.py publishes on real runs, then sync_site.py --check.
* quality  - check_quality.py --skip-tests.
* git      - no weight file is tracked.

Usage:
    python scripts/verify_site_benchmark_ledger.py --dry-run
    python scripts/verify_site_benchmark_ledger.py --mock
    python scripts/verify_site_benchmark_ledger.py --quants q4_k_m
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
from scripts.audit_quant_manifest import audit_manifest
from scripts.build_release_manifest import build_manifest
from scripts.check_push_readiness import check_git
from scripts.run_full_weightless_release import FIXTURE_RELEASE_MANIFEST
from scripts.run_live_quant_build import drive_problems
from scripts.sync_bench_docs import figures_match

VARIANTS = ("q4_k_m", "q8_0")
ROW_KINDS = ("tiers", "baselines", "candidates", "artifacts")
FIGURE_FIELDS = ("p95_latency_ms", "tokens_per_second", "peak_rss_bytes")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.js"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\site-ledger-verify")
REPORT_NAME = "site-benchmark-ledger.json"

MOCK_SITE: dict = {
    "tiers": [
        {"tier": "tier0_local_rig", "measured": True, "p95_latency_ms": 1.0, "tokens_per_second": 1.0, "peak_rss_bytes": 1024},
        {"tier": "tier1_constrained_cpu", "measured": False, "status": "pending", "p95_latency_ms": None},
    ],
    "baselines": [{"name": "base-7b", "measured": False, "status": "awaiting hardware"}],
    "candidates": [{"name": "q4_k_m", "measured": False, "label": "awaiting rerun"}],
    "artifacts": [],
}
MOCK_REPORT_FIGURES: list[dict] = [
    {"p95_latency_ms": 1.0, "tokens_per_second": 1.0, "peak_rss_mib": 0}
]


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


def report_figures(benchmarks_dir: Path) -> list[dict]:
    """Every figure recorded by a measured report (for support checks)."""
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
        for kind in ("tiers", "candidates"):
            for row in payload.get(kind) or []:
                if not isinstance(row, dict):
                    continue
                if all(row.get(field) is not None for field in FIGURE_FIELDS):
                    figures.append(
                        {
                            "p95_latency_ms": float(row["p95_latency_ms"]),
                            "tokens_per_second": float(row["tokens_per_second"]),
                            "peak_rss_mib": round(row["peak_rss_bytes"] / 1024**2),
                        }
                    )
    return figures


def row_name(row: dict, kind: str) -> str:
    for key in ("tier", "name", "label", "path"):
        if row.get(key):
            return str(row[key])
    return kind


def classify_rows(payload: dict, figures: list[dict]) -> dict:
    """Honesty classification for every tier/baseline/candidate/artifact row."""
    rows: list[dict] = []
    for kind in ROW_KINDS:
        for row in payload.get(kind) or []:
            if not isinstance(row, dict):
                continue
            name = row_name(row, kind)
            metrics = [field for field in FIGURE_FIELDS if row.get(field) is not None]
            measured = row.get("measured")
            label = row.get("status") or row.get("label")
            supported = None
            if len(metrics) == len(FIGURE_FIELDS):
                probe = {
                    "p95_latency_ms": float(row["p95_latency_ms"]),
                    "tokens_per_second": float(row["tokens_per_second"]),
                    "peak_rss_mib": round(row["peak_rss_bytes"] / 1024**2),
                }
                supported = any(figures_match(probe, figure) for figure in figures)
            if measured is True:
                status = "measured" if supported is not False else "unsupported"
            elif metrics:
                status = "unmeasured_with_metrics"
            elif label or measured is False:
                status = "labelled"
            else:
                status = "unlabelled"
            rows.append(
                {
                    "kind": kind.rstrip("s"),
                    "name": name,
                    "measured": measured,
                    "label": label,
                    "metrics": metrics,
                    "supported": supported,
                    "status": status,
                }
            )
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    problems = [
        f"{row['kind']}:{row['name']} is {row['status']}"
        for row in rows
        if row["status"] in {"unlabelled", "unmeasured_with_metrics", "unsupported"}
    ]
    return {
        "rows": rows,
        "by_status": dict(sorted(counts.items())),
        "problems": problems,
        "ok": not problems,
    }


def manifest_stage(args: argparse.Namespace) -> dict:
    if args.mock:
        return {"mock": True, **audit_manifest(FIXTURE_RELEASE_MANIFEST, None)}
    artifact_dir = args.model_dir / "artifacts" / "student-multi-v6" / "q4_k_m"
    try:
        manifest = build_manifest(
            artifact_dir,
            task_configs=sorted((REPO_ROOT / "configs" / "tasks").glob("*.yaml")),
            benchmark_dir=args.benchmarks_dir,
        )
    except (OSError, ValueError) as exc:
        return {"ok": False, "mock": False, "problems": [str(exc)]}
    return {"mock": False, **audit_manifest(manifest, None)}


def build(args: argparse.Namespace, runner=subprocess.run) -> dict:
    if not isinstance(args.quants, list):
        args.quants = [item.strip().casefold() for item in str(args.quants).split(",") if item.strip()]
    if not hasattr(args, "tiers"):
        args.tiers = list(sqsr.TIERS)
    site_payload = MOCK_SITE if args.mock else load_js_payload(args.site_data)
    figures = MOCK_REPORT_FIGURES if args.mock else report_figures(args.benchmarks_dir)
    stages = {
        "paths": {
            "ok": not (path_problems := drive_problems(args.model_dir)),
            "problems": path_problems,
        },
        "bench": sqsr.command_stage("bench", args, runner),
        "profile": sqsr.command_stage("profile", args, runner),
        "manifest": manifest_stage(args),
        "site_rows": classify_rows(site_payload or {}, figures)
        if site_payload is not None
        else {"ok": True, "label": f"unmeasured: no site payload at {args.site_data}", "rows": [], "by_status": {}, "problems": []},
        "site": sqsr.site_stage(args, runner),
        "quality": sqsr.quality_stage(runner),
        "git": {"ok": True, "skipped": "mock", "files": []} if args.mock else check_git(REPO_ROOT),
    }
    return {
        "schema_version": 1,
        "generated_by": "scripts/verify_site_benchmark_ledger.py",
        "mock": args.mock,
        "quants": args.quants,
        "tiers": list(args.tiers),
        "stages": stages,
        "ok": all(entry.get("ok") for entry in stages.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify the site benchmark ledger and sync it."
    )
    parser.add_argument("--quants", default="q4_k_m,q8_0")
    parser.add_argument("--tiers", default=",".join(sqsr.TIERS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock", action="store_true", help="offline: no model calls, no site rewrite")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.quants = [item.strip().casefold() for item in args.quants.split(",") if item.strip()]
    args.tiers = [item.strip() for item in args.tiers.split(",") if item.strip()]
    unknown = [item for item in args.quants if item not in VARIANTS] + [
        item for item in args.tiers if item not in sqsr.TIERS
    ]
    if unknown:
        parser.error(f"unknown quant or tier: {unknown}")

    if args.dry_run:
        print("[dry-run] no model calls, no files written")
        print(f"paths: model_dir={args.model_dir}")
        print(f"bench: tiers {args.tiers}")
        print("profile: profile_quants -> benchmarks dir")
        print("manifest: metadata checksums, weights excluded")
        print(f"site_rows: classify {', '.join(ROW_KINDS)} in {args.site_data}")
        print("site: publish skipped; sync_site --check will run; quality: check_quality --skip-tests")
        return 0

    report = build(args)
    for name, entry in report["stages"].items():
        marker = "PASS" if entry.get("ok") else "FAIL"
        if name in {"bench", "profile"}:
            detail = entry.get("label") or f"{len(entry.get('rows') or [])} command(s)"
        elif name == "manifest":
            detail = (
                f"{entry['checksums']} checksum(s), {entry['excluded']} excluded, "
                f"{entry['weights_hashed']} hashed weight(s)"
            )
        elif name == "site_rows":
            detail = entry.get("label") or f"rows by status: {entry['by_status']}"
            if entry.get("problems"):
                detail += f"; problems: {entry['problems'][:3]}"
        elif name == "site":
            detail = ", ".join(f"{row['step']}={row['exit']}" for row in entry["rows"])
        elif name == "quality":
            detail = f"exit={entry.get('exit')}" if "exit" in entry else entry.get("problem")
        elif name == "paths":
            detail = entry["problems"] or "routed ok"
        else:
            detail = entry.get("skipped") or f"{len(entry.get('files') or [])} tracked weight file(s)"
        print(f"{marker}  {name:<9} {detail}")
    print("site benchmark ledger verified" if report["ok"] else "site benchmark ledger FAILED")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
