#!/usr/bin/env python3
"""Canonical honesty gate across artifacts, gates, docs and benchmarks.

This is the single consolidated gate: it keeps its original surface checks
and folds in the hardened checks from the v2-v5 variants.

Sections:

* artifacts  - every requested Q8_0/Q4_K_M GGUF resolves, is non-empty and
               gets a SHA-256; missing or mocked rows stay labelled
               ``unmeasured``.
* gates      - per-task deterministic gate after think stripping (mkdir
               allow-list, safe CLI, strict JSON, valid regex).
* surfaces   - the measured figures quoted by README.md and the site payload
               must agree with each other, and the hardware-tier gates in
               MODEL_CARD.md (accuracy, p95) must equal configs/targets.yaml.
* placeholders - reports keep explicit mock/measured labels and unmeasured
               baseline/candidate/hardware-tier rows never carry numbers.
* records    - the v2 record invariants (derived human sizes, passed vs its
               gates, rates in [0, 1], p95 >= mean, counts <= total).
* metadata   - measured reports are reproducible (timestamp, model path,
               system info, explicit all_tiers_pass agreeing with the tiers).
* plausibility - metrics are physically possible and artifact sizes are not
               silently zero.
* identity   - reports name their artifact and candidate labels match their
               GGUF paths.
* arithmetic - every rate equals its count / total.
* linkage    - the newest report per quant points at an existing GGUF.

Usage:
    python scripts/gate_quant_honesty.py --dry-run
    python scripts/gate_quant_honesty.py --mock
    python scripts/gate_quant_honesty.py --quants Q4_K_M --tasks cli_helper
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.gate_quant_honesty_v2 import artifact_linkage, record_problems_v2
from scripts.gate_quant_honesty_v3 import MOCK_REPORTS as V3_MOCK_REPORTS
from scripts.gate_quant_honesty_v3 import audit_metadata, measured_reports
from scripts.gate_quant_honesty_v4 import identity_audit, plausibility_audit
from scripts.gate_quant_honesty_v5 import arithmetic_audit
from scripts.sync_bench_docs import figures_match, readme_figures, site_figures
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
DEFAULT_MODEL_CARD = REPO_ROOT / "MODEL_CARD.md"
DEFAULT_TARGETS = REPO_ROOT / "configs" / "targets.yaml"
DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\quant-honesty-gate")
REPORT_NAME = "gate-quant-honesty.json"
# | `tier` | RAM | runtime / quant | accuracy | p95 ms |
TIER_ROW_RE = re.compile(
    r"^\|\s*`?([A-Za-z0-9_]+)`?\s*\|[^|]*\|[^|]*\|\s*([0-9.]+)\s*\|\s*([0-9]+)\s*ms\s*\|",
    re.MULTILINE,
)

MOCK_SURFACE_FIGURES: dict[str, dict] = {
    "README.md": {"p95_latency_ms": 776.6, "tokens_per_second": 58.6, "peak_rss_mib": 206},
    "site": {"p95_latency_ms": 776.55, "tokens_per_second": 58.62, "peak_rss_mib": 206},
}
MOCK_TIER_GATES: tuple[dict, dict] = (
    {"tier0_local_rig": {"accuracy": 0.95, "p95_ms": 1500.0}},
    {"tier0_local_rig": {"accuracy": 0.95, "p95_ms": 1500.0}},
)


def documented_tier_gates(path: Path) -> dict[str, dict]:
    """Tier gates from the MODEL_CARD markdown table."""
    if not path.is_file():
        return {}
    rows = {}
    for match in TIER_ROW_RE.finditer(path.read_text(encoding="utf-8")):
        name = match.group(1)
        if name.casefold() == "tier":
            continue
        rows[name] = {"accuracy": float(match.group(2)), "p95_ms": float(match.group(3))}
    return rows


def configured_tier_gates(path: Path) -> dict[str, dict]:
    """Tier gates from configs/targets.yaml."""
    import yaml

    if not path.is_file():
        return {}
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {
        name: {
            "accuracy": float(tier["benchmark_thresholds"]["min_task_accuracy"]),
            "p95_ms": float(tier["benchmark_thresholds"]["max_p95_latency_ms"]),
        }
        for name, tier in (payload.get("tiers") or {}).items()
    }


def compare_tier_gates(documented: dict, configured: dict) -> dict:
    """Documented gates must equal configured ones; gaps are labelled."""
    rows = []
    problems = []
    for name, values in documented.items():
        expected = configured.get(name)
        if expected is None:
            rows.append(
                {
                    "tier": name,
                    "documented": values,
                    "configured": None,
                    "ok": None,
                    "label": f"unmeasured: {name} is not a configured tier",
                }
            )
            continue
        ok = values == expected
        rows.append({"tier": name, "documented": values, "configured": expected, "ok": ok, "label": None})
        if not ok:
            problems.append(f"{name}: documented {values} but configured {expected}")
    for name, values in configured.items():
        if name not in documented:
            rows.append(
                {
                    "tier": name,
                    "documented": None,
                    "configured": values,
                    "ok": None,
                    "label": f"unmeasured: {name} is configured but not documented",
                }
            )
    return {"rows": rows, "problems": problems, "ok": not problems}


def surface_figures(readme: Path, site_data: Path) -> dict[str, dict]:
    figures: dict[str, dict] = {}
    if readme.is_file():
        values = readme_figures(readme.read_text(encoding="utf-8"))
        if values is not None:
            figures["README.md"] = values
    if site_data.is_file():
        payload = json.loads(site_data.read_text(encoding="utf-8-sig"))
        values = site_figures(payload)
        if values is not None:
            figures["site"] = values
    return figures


def compare_surfaces(figures: dict[str, dict]) -> dict:
    """Every documented surface must quote the same measured figures."""
    problems = []
    for left, right in combinations(sorted(figures), 2):
        if not figures_match(figures[left], figures[right]):
            problems.append(f"{left} {figures[left]} != {right} {figures[right]}")
    return {
        "surfaces": sorted(figures),
        "figures": figures,
        "problems": problems,
        "ok": not problems,
    }


def record_audit(benchmarks_dir: Path, *, mock: bool) -> dict:
    """The v2 record invariants over every measured report."""
    records = list(V3_MOCK_REPORTS) if mock else measured_reports(benchmarks_dir)
    findings = [
        {"report": name, "problems": record_problems_v2(name, payload)}
        for name, payload in records
    ]
    problems = [problem for finding in findings for problem in finding["problems"]]
    return {
        "reports": len(findings),
        "clean": sum(1 for finding in findings if not finding["problems"]),
        "findings": findings,
        "problems": problems,
        "ok": not problems,
    }


def verify(
    model_dir: Path,
    benchmarks_dir: Path,
    readme: Path,
    model_card: Path,
    site_data: Path,
    targets: Path,
    quants: list[str],
    tasks: list[str],
    *,
    mock: bool,
) -> dict:
    artifacts = check_artifacts(model_dir, quants, tasks, mock=mock)
    gates = guardrail_rows(tasks)
    if mock:
        figures = dict(MOCK_SURFACE_FIGURES)
        documented, configured = MOCK_TIER_GATES
    else:
        figures = surface_figures(readme, site_data)
        documented = documented_tier_gates(model_card)
        configured = configured_tier_gates(targets)
    surfaces = compare_surfaces(figures)
    tier_gates = compare_tier_gates(documented, configured)
    placeholders = check_benchmarks(benchmarks_dir, site_data, mock=mock)
    records = record_audit(benchmarks_dir, mock=mock)
    metadata = audit_metadata(benchmarks_dir, mock=mock)
    plausibility = plausibility_audit(benchmarks_dir, mock=mock)
    identity = identity_audit(benchmarks_dir, quants, mock=mock)
    arithmetic = arithmetic_audit(benchmarks_dir, mock=mock)
    linkage = artifact_linkage(benchmarks_dir, quants, mock=mock)
    checks = {
        "artifacts": artifacts["ok"],
        "gates": all(entry["ok"] for entry in gates.values()),
        "surfaces": surfaces["ok"],
        "tier_gates": tier_gates["ok"],
        "placeholders": placeholders["ok"],
        "records": records["ok"],
        "metadata": metadata["ok"],
        "plausibility": plausibility["ok"],
        "identity": identity["ok"],
        "arithmetic": arithmetic["ok"],
        "linkage": linkage["ok"],
    }
    return {
        "schema_version": 2,
        "generated_by": "scripts/gate_quant_honesty.py",
        "mock": mock,
        "artifacts": artifacts,
        "gates": gates,
        "surfaces": surfaces,
        "tier_gates": tier_gates,
        "placeholders": placeholders,
        "records": records,
        "metadata": metadata,
        "plausibility": plausibility,
        "identity": identity,
        "arithmetic": arithmetic,
        "linkage": linkage,
        "checks": checks,
        "failed_checks": sorted(name for name, value in checks.items() if not value),
        "ok": all(checks.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Honesty gate across artifacts, gates, docs surfaces and benchmarks."
    )
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--readme", type=Path, default=DEFAULT_README)
    parser.add_argument("--model-card", type=Path, default=DEFAULT_MODEL_CARD)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--targets-config", type=Path, default=DEFAULT_TARGETS)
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
        print(f"surfaces: {args.readme} and {args.site_data} must agree; {args.model_card} vs {args.targets_config}")
        print(f"placeholders: label and placeholder audit of {args.benchmarks_dir}")
        return 0

    summary = verify(
        args.model_dir, args.benchmarks_dir, args.readme, args.model_card,
        args.site_data, args.targets_config, quants, tasks, mock=args.mock,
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
    surfaces = summary["surfaces"]
    print(
        f"surfaces     {len(surfaces['surfaces'])} surface(s) agree="
        f"{surfaces['ok']}: {surfaces['surfaces']}"
    )
    for problem in surfaces["problems"]:
        print(f"DRIFT {problem}")
    tier_gates = summary["tier_gates"]
    checked = sum(1 for row in tier_gates["rows"] if row["ok"] is not None)
    labelled = sum(1 for row in tier_gates["rows"] if row["label"])
    print(f"tier gates   {checked} tier(s) compared, {labelled} labelled gap(s), ok={tier_gates['ok']}")
    for problem in tier_gates["problems"]:
        print(f"DRIFT {problem}")
    placeholders = summary["placeholders"]
    print(
        f"placeholders {placeholders['reports']} report(s), "
        f"{len(placeholders['warnings'])} warning(s), "
        f"{len(placeholders['problems'])} problem(s)"
    )
    records = summary["records"]
    print(f"records      {records['clean']}/{records['reports']} report(s) clean")
    metadata = summary["metadata"]
    print(f"metadata     {metadata['clean']}/{metadata['measured_reports']} report(s) reproducible")
    plausibility = summary["plausibility"]
    print(
        f"plausibility {plausibility['clean']}/{plausibility['reports']} report(s) plausible, "
        f"{len(plausibility['warnings'])} warning(s)"
    )
    identity = summary["identity"]
    print(f"identity     {len(identity['rows'])} report(s) checked, {len(identity['problems'])} problem(s)")
    arithmetic = summary["arithmetic"]
    print(f"arithmetic   {arithmetic['clean']}/{arithmetic['reports']} report(s) consistent")
    linkage = summary["linkage"]
    print(
        f"linkage      {len(linkage['rows'])} quant(s) linked, "
        f"{len(linkage['problems'])} problem(s)"
    )
    if summary["failed_checks"]:
        print(f"failed checks: {summary['failed_checks']}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    print("honesty gate passed" if summary["ok"] else "honesty gate FAILED")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
