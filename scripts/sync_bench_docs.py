#!/usr/bin/env python3
"""Detect drift between measured benchmark reports and the docs/site.

Compares the newest non-mock benchmark report under artifacts/benchmarks with
the figures quoted in README.md and the synced site payload. Unmeasured site
rows must stay empty placeholders.

Usage:
    python scripts/sync_bench_docs.py --check
    python scripts/sync_bench_docs.py --dry-run
    python scripts/sync_bench_docs.py --report-dir artifacts/benchmarks --readme README.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_DIR = Path("artifacts/benchmarks")
DEFAULT_README = REPO_ROOT / "README.md"
DEFAULT_SITE_DATA = REPO_ROOT / "docs" / "data" / "benchmarks.json"
MEASUREMENT_FIELDS = (
    "artifact_bytes",
    "peak_rss_bytes",
    "p95_latency_ms",
    "tokens_per_second",
    "verifier_pass_rate",
)
README_RE = re.compile(
    r"p95 ([\d.]+) ms, ([\d.]+) tokens per second and (\d+) MiB"
)


def latest_measured_report(report_dir: Path, quant: str | None = None) -> Path | None:
    """Newest non-mock report, preferring the documented quant then students."""
    if not report_dir.is_dir():
        return None
    candidates: list[dict] = []
    for path in report_dir.rglob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (
            isinstance(payload, dict)
            and payload.get("tiers")
            and payload.get("mock") is False
        ):
            continue
        candidates.append(
            {
                "path": path,
                "model": str(payload.get("model_path", "")).casefold(),
                "mtime": path.stat().st_mtime,
                "name": path.name,
            }
        )
    if not candidates:
        return None
    if quant:
        matched = [item for item in candidates if quant in item["model"]]
        if matched:
            candidates = matched
    student = [item for item in candidates if "student" in item["model"]]
    pool = student or candidates
    return max(pool, key=lambda item: (item["mtime"], item["name"]))["path"]


def documented_quant(readme_text: str) -> str | None:
    """The quantization label the README quotes, if any."""
    labels = re.findall(r"q\d+(?:_k_m|_0)", readme_text.casefold())
    latest = [
        found
        for line in readme_text.splitlines()
        if "latest measured" in line.casefold()
        for found in re.findall(r"q\d+(?:_k_m|_0)", line.casefold())
    ]
    if latest:
        return latest[0]
    unique = sorted(set(labels))
    return unique[0] if len(unique) == 1 else None


def report_figures(payload: dict) -> dict:
    tier = payload["tiers"][0]
    return {
        "p95_latency_ms": float(tier["p95_latency_ms"]),
        "tokens_per_second": float(tier["tokens_per_second"]),
        "peak_rss_mib": round(tier["peak_rss_bytes"] / 1024**2),
    }


def readme_figures(text: str) -> dict | None:
    match = README_RE.search(text)
    if match is None:
        return None
    return {
        "p95_latency_ms": float(match.group(1)),
        "tokens_per_second": float(match.group(2)),
        "peak_rss_mib": int(match.group(3)),
    }


def site_figures(payload: dict) -> dict | None:
    tiers = [tier for tier in payload.get("tiers") or [] if tier.get("measured")]
    if not tiers:
        return None
    tier = tiers[0]
    return {
        "p95_latency_ms": float(tier["p95_latency_ms"]),
        "tokens_per_second": float(tier["tokens_per_second"]),
        "peak_rss_mib": round(tier["peak_rss_bytes"] / 1024**2),
    }


def placeholder_problems(payload: dict) -> list[str]:
    problems = []
    for row in (payload.get("tiers") or []) + (payload.get("candidates") or []):
        if row.get("measured"):
            continue
        label = row.get("tier") or row.get("name") or "unnamed"
        for name in MEASUREMENT_FIELDS:
            if row.get(name) is not None:
                problems.append(f"{label}: unmeasured but has {name}")
    return problems


def figures_match(expected: dict, actual: dict) -> bool:
    """README rounds, so p95 and throughput are allowed a tenth."""
    return (
        abs(expected["p95_latency_ms"] - actual["p95_latency_ms"]) <= 0.1
        and abs(expected["tokens_per_second"] - actual["tokens_per_second"]) <= 0.1
        and expected["peak_rss_mib"] == actual["peak_rss_mib"]
    )


def audit(report_dir: Path, readme: Path, site_data: Path) -> dict:
    readme_text = readme.read_text(encoding="utf-8")
    report_path = latest_measured_report(report_dir, documented_quant(readme_text))
    site = json.loads(site_data.read_text(encoding="utf-8")) if site_data.is_file() else {}
    placeholders = placeholder_problems(site) if site else []
    if report_path is None:
        return {
            "ok": not placeholders,
            "report": None,
            "note": "no measured report found; nothing to compare",
            "placeholders": placeholders,
        }
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected = report_figures(report)
    readme_values = readme_figures(readme_text)
    site_values = site_figures(site) if site else None
    readme_ok = readme_values is not None and figures_match(expected, readme_values)
    site_ok = site_values is not None and figures_match(expected, site_values)
    return {
        "ok": readme_ok and site_ok and not placeholders,
        "report": str(report_path),
        "expected": expected,
        "readme": readme_values,
        "readme_ok": readme_ok,
        "site": site_values,
        "site_ok": site_ok,
        "placeholders": placeholders,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check docs/site figures against the measured benchmark reports."
    )
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--readme", type=Path, default=DEFAULT_README)
    parser.add_argument("--site-data", type=Path, default=DEFAULT_SITE_DATA)
    parser.add_argument("--check", action="store_true", help="exit 1 on drift")
    parser.add_argument(
        "--dry-run", action="store_true", help="report only, always exit 0"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.readme.is_file():
        parser.error(f"README not found: {args.readme}")
    result = audit(args.report_dir, args.readme, args.site_data)
    print(json.dumps(result, indent=2))
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    if args.check and not result["ok"]:
        print("error: documentation drift detected", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
