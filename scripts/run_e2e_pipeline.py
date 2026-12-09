#!/usr/bin/env python3
"""Chain artifact checks, task smoke checks and benchmark/docs consistency.

Three stages, each reusing the standalone tool that owns it:

* artifacts  - scripts/verify_quants.py: Q8_0/Q4_K_M GGUFs exist, are non-empty
               and get SHA-256 checksums under D:\\Weightless\\v0.1.0.
* smoke      - scripts/smoke_test_models.py: one fixed prompt per task/quant,
               think-stripped and gated (safe CLI, strict JSON, valid regex).
* bench_docs - scripts/sync_bench_docs.py: measured figures match README/site
               and unmeasured rows stay explicit placeholders.

--mock uses synthetic artifacts and offline predictors, so CI needs no D:
drive and no Ollama. --dry-run prints the resolved plan and runs nothing.
The JSON report defaults to D:\\Weightless\\v0.1.0\\reports\\e2e.

Usage:
    python scripts/run_e2e_pipeline.py --dry-run
    python scripts/run_e2e_pipeline.py --mock
    python scripts/run_e2e_pipeline.py --quants Q4_K_M --tasks cli_helper --mock
    python scripts/run_e2e_pipeline.py --endpoint http://localhost:11434
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import eval_model as em
from scripts import smoke_test_models as stm
from scripts import sync_bench_docs as sbd
from scripts import verify_quants as vq
from weightless.router import QUANTS

TASKS = stm.TASKS
STAGES = ("artifacts", "smoke", "bench_docs")
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_WORK_DIR = DEFAULT_MODEL_DIR / "reports" / "e2e"
DEFAULT_REPORT_DIR = REPO_ROOT / "artifacts" / "benchmarks"
DEFAULT_README = REPO_ROOT / "README.md"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.json"
DEFAULT_ENDPOINT = "http://localhost:11434"
MOCK_ARTIFACT_BYTES = 1024
REPORT_NAME = "e2e-report.json"


def parse_list(value: str, allowed: tuple[str, ...], parser, label: str) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [item for item in items if item not in allowed]
    if unknown:
        parser.error(f"unknown {label}: {unknown}")
    return items


def mock_artifact_entries(quants: list[str], tasks: list[str]) -> dict:
    """Deterministic stand-ins for GGUF checksums, never touching D:."""
    return {
        f"{task}:{quant}": {
            "path": f"mock://{task}/{quant}.gguf",
            "bytes": MOCK_ARTIFACT_BYTES,
            "sha256": hashlib.sha256(f"{task}:{quant}".encode()).hexdigest(),
        }
        for task in tasks
        for quant in quants
    }


def run_artifacts_stage(
    model_dir: Path, quants: list[str], tasks: list[str], *, mock: bool
) -> dict:
    """Every requested task/quant artifact must exist and be non-empty."""
    if mock:
        mock_entries = mock_artifact_entries(quants, tasks)
        return {"ok": True, "mock": True, "artifacts": mock_entries, "problems": []}
    payload = vq.verify(model_dir, {}, write_manifest=True)
    entries: dict = {}
    problems: list[str] = []
    for task in tasks:
        for quant in quants:
            key = f"{task}:{quant}"
            entry = payload["artifacts"].get(key)
            if entry is None or not entry.get("bytes"):
                problems.append(key)
            else:
                entries[key] = entry
    return {"ok": not problems, "mock": False, "artifacts": entries, "problems": problems}


def run_smoke_stage(
    quants: list[str],
    tasks: list[str],
    *,
    mock: bool,
    model_dir: Path,
    endpoint: str,
    model: str | None = None,
) -> dict:
    """Fixed prompt per task/quant, gated after think stripping."""
    if mock:
        predict_for = lambda quant, task: stm.mock_predictor(task)
    else:
        predict_for = lambda quant, task: em.make_http_predictor(
            model or stm.QUANT_MODELS[quant], endpoint, num_ctx=2048
        )
    results = stm.run_checks(quants, tasks, predict_for, model_dir, mock=mock)
    return {
        "ok": all(result["ok"] for result in results),
        "mock": mock,
        "results": results,
    }


def mock_bench_payloads() -> tuple[dict, dict]:
    """A measured report/site pair plus one explicitly unmeasured row."""
    tier = {
        "tier": "tier0_local_rig",
        "p95_latency_ms": 776.55,
        "tokens_per_second": 58.6,
        "peak_rss_bytes": 206 * 1024**2,
    }
    report = {"mock": False, "model_path": "mock://student-q4_k_m.gguf", "tiers": [tier]}
    site = {
        "tiers": [
            {**tier, "measured": True},
            {
                "tier": "tier1_constrained_cpu",
                "measured": False,
                "p95_latency_ms": None,
                "tokens_per_second": None,
                "peak_rss_bytes": None,
            },
        ],
        "candidates": [],
    }
    return report, site


def unmeasured_label_issues(payload: dict) -> list[str]:
    """Unmeasured rows must be labelled, not silently blank."""
    issues = []
    for row in (payload.get("tiers") or []) + (payload.get("candidates") or []):
        if row.get("measured"):
            continue
        label = str(row.get("status") or row.get("label") or "").casefold()
        if row.get("measured") is not False and "unmeasured" not in label and "pending" not in label:
            name = row.get("tier") or row.get("name") or "unnamed"
            issues.append(f"{name}: not explicitly labelled unmeasured")
    return issues


def run_bench_docs_stage(
    report_dir: Path, readme: Path, site_data: Path, *, mock: bool
) -> dict:
    """Measured figures must match the docs; placeholders must stay empty."""
    if mock:
        report, site = mock_bench_payloads()
        expected = sbd.report_figures(report)
        site_values = sbd.site_figures(site)
        placeholders = sbd.placeholder_problems(site) + unmeasured_label_issues(site)
        ok = (
            not placeholders
            and site_values is not None
            and sbd.figures_match(expected, site_values)
        )
        return {
            "ok": ok,
            "mock": True,
            "expected": expected,
            "site": site_values,
            "placeholders": placeholders,
        }
    result = sbd.audit(report_dir, readme, site_data)
    return {"ok": bool(result.get("ok")), "mock": False, **result}


def run_pipeline(args: argparse.Namespace) -> dict:
    stages = {}
    for stage in args.stages:
        if stage == "artifacts":
            stages[stage] = run_artifacts_stage(
                args.model_dir, args.quants, args.tasks, mock=args.mock
            )
        elif stage == "smoke":
            stages[stage] = run_smoke_stage(
                args.quants,
                args.tasks,
                mock=args.mock,
                model_dir=args.model_dir,
                endpoint=args.endpoint,
                model=args.model,
            )
        else:
            stages[stage] = run_bench_docs_stage(
                args.report_dir, args.readme, args.site_data, mock=args.mock
            )
    return {
        "stages": stages,
        "ok": all(entry["ok"] for entry in stages.values()),
        "mock": args.mock,
    }


def describe_plan(args: argparse.Namespace) -> list[str]:
    lines = []
    for stage in args.stages:
        if stage == "artifacts":
            lines.append(
                f"artifacts: verify {len(args.quants)} quant(s) x {len(args.tasks)} "
                f"task(s) under {args.model_dir}" + (" [mock fixtures]" if args.mock else "")
            )
        elif stage == "smoke":
            lines.append(
                f"smoke: {len(args.quants)} quant(s) x {len(args.tasks)} task(s) "
                + ("via offline mock predictors" if args.mock else f"via {args.endpoint}")
            )
        else:
            lines.append(
                f"bench_docs: audit {args.report_dir} against {args.readme} and "
                f"{args.site_data}" + (" [in-memory fixtures]" if args.mock else "")
            )
    return lines


def write_report(work_dir: Path, payload: dict) -> Path | None:
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        path = work_dir / REPORT_NAME
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"warning: could not write report to {work_dir}: {exc}", file=sys.stderr)
        return None
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the end-to-end check pipeline (artifacts, smoke, bench/docs)."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--stages", default=",".join(STAGES))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--readme", type=Path, default=DEFAULT_README)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", help="served model name override for smoke checks")
    parser.add_argument("--mock", action="store_true", help="offline fixtures, no D: or Ollama")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and run nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.quants = parse_list(args.quants, QUANTS, parser, "quant")
    args.tasks = parse_list(args.tasks, TASKS, parser, "task")
    args.stages = parse_list(args.stages, STAGES, parser, "stage")

    if args.dry_run:
        print("[dry-run] no stages run, no files written")
        for line in describe_plan(args):
            print(line)
        return 0

    summary = run_pipeline(args)
    for stage, entry in summary["stages"].items():
        marker = "PASS" if entry["ok"] else "FAIL"
        suffix = " (mock)" if entry.get("mock") else ""
        print(f"{marker}  {stage}{suffix}")
    path = write_report(args.work_dir, summary)
    if path is not None:
        print(f"report: {path}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
