#!/usr/bin/env python3
"""Check a benchmark report against a performance budget.

Budgets are a JSON object with any of p95_latency_ms, tokens_per_second (a
minimum) and peak_rss_mib, plus optional per-tier overrides under "tiers".
Unspecified metrics are not checked. Exits 1 on any violation.

Usage:
    python scripts/check_perf_budget.py --report artifacts/benchmarks/v6-real/benchmark-20261208T205024Z.json
    python scripts/check_perf_budget.py --report r.json --budget-file budget.json
    python scripts/check_perf_budget.py --report r.json --dry-run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# The p95 gate from the tier0 row in README; other metrics stay unchecked.
DEFAULT_BUDGET = {"p95_latency_ms": 1500.0}
METRICS = ("p95_latency_ms", "tokens_per_second", "peak_rss_mib")
# For throughput a bigger number is better, so the limit is a floor.
FLOORS = {"tokens_per_second"}


def load_budget(path: Path | None) -> dict:
    if path is None:
        return {"default": dict(DEFAULT_BUDGET), "tiers": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: budget must be a JSON object")
    tiers = payload.pop("tiers", {})
    unknown = sorted(set(payload) - set(METRICS))
    if unknown:
        raise ValueError(f"{path}: unknown budget metrics: {unknown}")
    return {"default": payload, "tiers": tiers}


def tier_metrics(tier: dict) -> dict:
    metrics = {}
    if tier.get("p95_latency_ms") is not None:
        metrics["p95_latency_ms"] = float(tier["p95_latency_ms"])
    if tier.get("tokens_per_second") is not None:
        metrics["tokens_per_second"] = float(tier["tokens_per_second"])
    if tier.get("peak_rss_bytes") is not None:
        metrics["peak_rss_mib"] = tier["peak_rss_bytes"] / 1024**2
    return metrics


def check(report: dict, budget: dict) -> list[dict]:
    """One finding per tier/metric that has a budget."""
    findings = []
    for tier in report.get("tiers") or []:
        name = str(tier.get("tier", "unnamed"))
        limits = {**budget["default"], **budget["tiers"].get(name, {})}
        metrics = tier_metrics(tier)
        for metric in METRICS:
            if metric not in limits or metric not in metrics:
                continue
            limit = float(limits[metric])
            actual = metrics[metric]
            ok = actual >= limit if metric in FLOORS else actual <= limit
            findings.append(
                {
                    "tier": name,
                    "metric": metric,
                    "actual": round(actual, 2),
                    "limit": limit,
                    "ok": ok,
                }
            )
    return findings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check a benchmark report against a budget.")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--budget-file", type=Path)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--dry-run", action="store_true", help="report only, always exit 0")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.report.is_file():
        parser.error(f"report not found: {args.report}")
    budget = load_budget(args.budget_file)
    findings = check(json.loads(args.report.read_text(encoding="utf-8")), budget)
    violations = [finding for finding in findings if not finding["ok"]]
    summary = {
        "report": str(args.report),
        "checks": len(findings),
        "violations": violations,
        "ok": not violations,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        for finding in findings:
            marker = "ok" if finding["ok"] else "OVER"
            print(
                f"{marker:<4} {finding['tier']:<32} {finding['metric']:<18} "
                f"actual={finding['actual']} limit={finding['limit']}"
            )
        print(f"budget: {len(violations)} violation(s) in {len(findings)} check(s)")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
