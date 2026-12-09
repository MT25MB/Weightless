#!/usr/bin/env python3
"""Check a benchmark report against a performance budget.

By default the budget comes from the hardware tiers in configs/targets.yaml:
max_p95_latency_ms caps p95 latency, min_task_accuracy floors the verifier
pass rate, max_tokens_per_second_drop_pct caps the throughput drop, and the
memory envelope's ram_gb caps peak process RSS. An explicit --budget-file
(JSON with p95_latency_ms, tokens_per_second, peak_rss_mib, verifier_pass_rate
or tps_drop_pct, plus optional per-tier overrides under "tiers") wins over it.
Unmeasured or unbudgeted metrics are skipped. Exits 1 on a breach only with
--fail-on-breach.

Usage:
    python scripts/check_perf_budget.py --report artifacts/benchmarks/v6-real/benchmark-20261208T205024Z.json
    python scripts/check_perf_budget.py --report r.json --fail-on-breach
    python scripts/check_perf_budget.py --report r.json --budget-file budget.json --dry-run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGETS_CONFIG = REPO_ROOT / "configs" / "targets.yaml"

# Fallback when no targets config is readable: the p95 gate from the tier0 row.
DEFAULT_BUDGET = {"p95_latency_ms": 1500.0}
METRICS = (
    "p95_latency_ms",
    "tokens_per_second",
    "peak_rss_mib",
    "verifier_pass_rate",
    "tps_drop_pct",
)
# For these a bigger number is better, so the limit is a floor.
FLOORS = {"tokens_per_second", "verifier_pass_rate"}
# How targets.yaml thresholds map onto report metrics.
THRESHOLD_MAP = {
    "max_p95_latency_ms": "p95_latency_ms",
    "min_task_accuracy": "verifier_pass_rate",
    "max_tokens_per_second_drop_pct": "tps_drop_pct",
}


def load_targets_budget(path: Path) -> dict:
    """Per-tier budgets from configs/targets.yaml, keyed by tier name."""
    import yaml

    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    tiers: dict[str, dict] = {}
    for name, tier in (payload.get("tiers") or {}).items():
        budget: dict[str, float] = {}
        for threshold, metric in THRESHOLD_MAP.items():
            value = (tier.get("benchmark_thresholds") or {}).get(threshold)
            if value is not None:
                budget[metric] = float(value)
        ram_gb = (tier.get("memory_envelope") or {}).get("ram_gb")
        if ram_gb is not None:
            budget["peak_rss_mib"] = float(ram_gb) * 1024
        tiers[str(name)] = budget
    default = {} if tiers else dict(DEFAULT_BUDGET)
    return {"default": default, "tiers": tiers}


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


def resolve_budget(args: argparse.Namespace) -> dict:
    if args.budget_file is not None:
        return load_budget(args.budget_file)
    if args.targets_config.is_file():
        return load_targets_budget(args.targets_config)
    return {"default": dict(DEFAULT_BUDGET), "tiers": {}}


def tier_metrics(tier: dict) -> dict:
    metrics = {}
    if tier.get("p95_latency_ms") is not None:
        metrics["p95_latency_ms"] = float(tier["p95_latency_ms"])
    if tier.get("tokens_per_second") is not None:
        metrics["tokens_per_second"] = float(tier["tokens_per_second"])
    if tier.get("peak_rss_bytes") is not None:
        metrics["peak_rss_mib"] = tier["peak_rss_bytes"] / 1024**2
    if tier.get("verifier_pass_rate") is not None:
        metrics["verifier_pass_rate"] = float(tier["verifier_pass_rate"])
    if tier.get("tps_drop_pct") is not None:
        metrics["tps_drop_pct"] = float(tier["tps_drop_pct"])
    return metrics


def check(report: dict, budget: dict) -> list[dict]:
    """One finding per tier/metric that has a budget and a measured value."""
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
    parser.add_argument("--budget-file", type=Path, help="JSON budget overriding targets.yaml")
    parser.add_argument("--targets-config", type=Path, default=DEFAULT_TARGETS_CONFIG)
    parser.add_argument("--fail-on-breach", action="store_true", help="exit 1 on a breach")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--dry-run", action="store_true", help="report only, always exit 0")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.report.is_file():
        parser.error(f"report not found: {args.report}")
    budget = resolve_budget(args)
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
        print(f"budget: {len(violations)} breach(es) in {len(findings)} check(s)")
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    if args.fail_on_breach and violations:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
