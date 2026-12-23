#!/usr/bin/env python3
"""Compare two benchmark snapshots and print a delta table.

Snapshots are the JSON payloads written by sync_site / bench_targets or
eval_model (a dict with ``tiers`` and/or ``candidates``), or a
``docs/data/benchmarks.js`` export. Rows are keyed by the name they declare
plus their task and quant, so the same tier can be compared per task and per
quant. Every metric cell keeps ``pending/unmeasured`` explicit:

    pending/unmeasured -> 0.84   newly_measured (base side stays None, not 0)
    0.84 -> pending/unmeasured   regression_missing
    pending/unmeasured -> ...    still_pending

Usage:
    python scripts/compare_runs.py --base a.json --candidate b.json
    python scripts/compare_runs.py --base a.json --candidate b.json --json
    python scripts/compare_runs.py --base a.json --candidate b.json --fail-on-regression
    python scripts/compare_runs.py --base docs/data/benchmarks.js --candidate b.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import TypeGuard

METRICS = (
    "verifier_pass_rate",
    "p50_latency_ms",
    "p95_latency_ms",
    "tokens_per_second",
    "peak_rss_bytes",
)
LABELS = {
    "verifier_pass_rate": "pass rate",
    "p50_latency_ms": "p50 (ms)",
    "p95_latency_ms": "p95 (ms)",
    "tokens_per_second": "tok/s",
    "peak_rss_bytes": "peak RSS (B)",
}
# A delta is a regression when it moves away from the better direction.
HIGHER_IS_BETTER = frozenset({"verifier_pass_rate", "tokens_per_second"})
LOWER_IS_BETTER = frozenset({"p50_latency_ms", "p95_latency_ms", "peak_rss_bytes"})
BUCKETS = ("wrapper_leak", "schema_syntax_error", "policy_violation", "semantic_miss")
PENDING = "pending/unmeasured"
JS_ASSIGNMENT_RE = re.compile(r"=\s*(\{.*\})\s*;?\s*$", re.DOTALL)


def load_snapshot(path: Path) -> dict:
    """Read a JSON snapshot, or the object assigned in a benchmarks.js export."""
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".js":
        match = JS_ASSIGNMENT_RE.search(text)
        if match is None:
            raise ValueError(f"{path}: no JSON object assignment found")
        text = match.group(1)
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return payload


def row_key(row: dict) -> str:
    """(tier|name, task, quant) - only the parts the row actually declares."""
    name = row.get("tier") or row.get("name") or ""
    task = row.get("task") or row.get("task_id") or row.get("task_type") or ""
    quant = row.get("quant") or row.get("quantization") or ""
    return "|".join(str(part) for part in (name, task, quant) if part)


def rows_by_key(payload: dict) -> dict[str, dict]:
    """Every named tier or candidate row of a snapshot, keyed by row_key.

    A collection that is present but not a list is refused: silently treating
    it as empty would let a malformed snapshot compare as "no regressions".
    """
    rows: dict[str, dict] = {}
    for collection in ("tiers", "candidates"):
        entries = payload.get(collection)
        if entries is None:
            continue
        if not isinstance(entries, list):
            raise TypeError(
                f"{collection} must be a list of rows, got {type(entries).__name__}"
            )
        for row in entries:
            if not isinstance(row, dict):
                continue
            key = row_key(row)
            if key:
                rows[key] = row
    return rows


def is_measured(row: dict | None) -> TypeGuard[dict]:
    """Only an explicit measured flag counts; absent rows are unmeasured."""
    return row is not None and row.get("measured") is True


def bucket_value(row: dict | None, bucket: str) -> int | None:
    """One bucket count, or None when that side is unmeasured.

    A measured row that omits a bucket counted zero failures of that kind;
    an unmeasured row stays None - it is never coerced to 0.
    """
    if not is_measured(row):
        return None
    return (row.get("failure_buckets") or {}).get(bucket, 0)


def summarize_deltas(cells: dict, buckets: dict) -> dict:
    """Net improvements vs. regressions across metrics and failure buckets."""
    improvements = 0
    regressions = 0
    for metric, value in cells.items():
        delta = value["delta"]
        if not delta:
            continue
        if metric in HIGHER_IS_BETTER:
            direction = 1
        elif metric in LOWER_IS_BETTER:
            direction = -1
        else:
            continue
        if delta * direction > 0:
            improvements += 1
        else:
            regressions += 1
    for value in buckets.values():
        delta = value["delta"]
        if not delta:
            continue
        if delta < 0:
            improvements += 1
        else:
            regressions += 1
    return {"improvements": improvements, "regressions": regressions}


TRANSITIONS = {
    "newly_measured": "pending/unmeasured -> measured",
    "regression_missing": "measured -> pending/unmeasured",
    "still_pending": "unchanged_pending",
    "measured": "unchanged_measured",
}


def summarize_transitions(entries: list[dict]) -> dict:
    """Group row keys by their measured-state transition."""
    summary: dict[str, list[str]] = {
        "pending/unmeasured -> measured": [],
        "measured -> pending/unmeasured": [],
        "unchanged_pending": [],
        "unchanged_measured": [],
    }
    for entry in entries:
        summary[TRANSITIONS[entry["status"]]].append(entry["key"])
    return summary


def threshold_breaches(entries: list[dict], thresholds: dict[str, int | None]) -> list[str]:
    """Rows whose signed bucket delta exceeds its configured limit.

    A pending side has no delta, so it can never breach a threshold - it is
    never coerced to 0.
    """
    breaches = []
    for entry in entries:
        for bucket, limit in thresholds.items():
            if limit is None:
                continue
            delta = entry["buckets"][bucket]["delta"]
            if delta is not None and delta > limit:
                breaches.append(
                    f"{entry['key']}: {bucket} delta {delta:+g} exceeds max {limit:+g}"
                )
    return breaches


def compare_cell(
    base_row: dict,
    candidate_row: dict,
    metric: str,
    *,
    base_measured: bool,
    candidate_measured: bool,
) -> dict:
    """One metric on one row: both values are kept, a missing side stays None.

    A delta exists only when both sides are explicitly measured.
    """
    before = base_row.get(metric)
    after = candidate_row.get(metric)
    if base_measured and candidate_measured and before is not None and after is not None:
        return {
            "base": before,
            "candidate": after,
            "delta": round(after - before, 6),
            "status": "measured",
        }
    if not base_measured and not candidate_measured:
        return {"base": before, "candidate": after, "delta": None, "status": "still_pending"}
    if after is not None and before is None:
        return {"base": before, "candidate": after, "delta": None, "status": "newly_measured"}
    if before is not None and after is None:
        return {"base": before, "candidate": after, "delta": None, "status": "regression_missing"}
    return {"base": before, "candidate": after, "delta": None, "status": "still_pending"}


def is_regression(metric: str, delta: float | None) -> bool:
    if delta is None:
        return False
    if metric in HIGHER_IS_BETTER:
        return delta < 0
    if metric in LOWER_IS_BETTER:
        return delta > 0
    return False


def compare(base: dict, candidate: dict) -> list[dict]:
    """Per-row, per-metric comparison; pending cells are never coerced."""
    base_rows = rows_by_key(base)
    candidate_rows = rows_by_key(candidate)
    entries = []
    for key in sorted(set(base_rows) | set(candidate_rows)):
        left_row = base_rows.get(key)
        right_row = candidate_rows.get(key)
        left = left_row or {}
        right = right_row or {}
        base_measured = is_measured(left_row)
        candidate_measured = is_measured(right_row)
        if candidate_measured and not base_measured:
            status = "newly_measured"
        elif base_measured and not candidate_measured:
            status = "regression_missing"
        elif not base_measured and not candidate_measured:
            status = "still_pending"
        else:
            status = "measured"
        cells = {
            metric: compare_cell(
                left,
                right,
                metric,
                base_measured=base_measured,
                candidate_measured=candidate_measured,
            )
            for metric in METRICS
        }
        buckets = {}
        for bucket in BUCKETS:
            before = bucket_value(left_row, bucket)
            after = bucket_value(right_row, bucket)
            buckets[bucket] = {
                "base": before,
                "candidate": after,
                "delta": (
                    round(after - before, 6)
                    if before is not None and after is not None
                    else None
                ),
            }
        summary = summarize_deltas(cells, buckets)
        # A bucket that grew is a regression too, not just a worse metric.
        regression = status == "regression_missing" or summary["regressions"] > 0
        entries.append(
            {
                "key": key,
                "name": left.get("tier") or left.get("name")
                or right.get("tier") or right.get("name") or key,
                "task": left.get("task_type") or right.get("task_type") or "",
                "quant": left.get("quant") or right.get("quant") or "",
                "status": status,
                "regression": regression,
                "summary": summary,
                "cells": cells,
                "buckets": buckets,
            }
        )
    return entries


def render_cell(value: dict) -> str:
    status = value["status"]
    if status == "measured":
        return f"{value['delta']:+.3f}"
    if status == "newly_measured":
        return f"{PENDING} -> {value['candidate']:g}"
    if status == "regression_missing":
        return f"{value['base']:g} -> {PENDING}"
    return PENDING


def render_buckets(entry: dict) -> str:
    """Only the buckets that moved; an absent side stays explicitly unmeasured."""
    parts = []
    for bucket, value in entry["buckets"].items():
        before = value["base"]
        after = value["candidate"]
        if before == after:
            continue
        parts.append(
            f"{bucket} "
            f"{PENDING if before is None else format(before, 'g')} -> "
            f"{PENDING if after is None else format(after, 'g')}"
        )
    return ", ".join(parts) or "-"


def render_markdown(entries: list[dict], base_name: str, candidate_name: str) -> str:
    lines = [
        f"# Run comparison: `{base_name}` vs `{candidate_name}`",
        "",
        "| Row | " + " | ".join(LABELS[metric] for metric in METRICS) + " | Buckets | Status |",
        "| --- | " + " | ".join("---:" for _ in METRICS) + " | --- | --- |",
    ]
    for entry in entries:
        cells = [render_cell(entry["cells"][metric]) for metric in METRICS]
        status = entry["status"]
        if entry["regression"] and status == "measured":
            status = "regression"
        lines.append(
            f"| {entry['key']} | " + " | ".join(cells)
            + f" | {render_buckets(entry)} | {status} |"
        )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare two benchmark snapshots (JSON or benchmarks.js)."
    )
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument(
        "--json", action="store_true", help="print the diff as JSON instead of Markdown"
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="exit 1 when any row lost data or a metric got worse",
    )
    for bucket in BUCKETS:
        parser.add_argument(
            f"--max-{bucket.replace('_', '-')}-delta",
            type=int,
            default=None,
            metavar="N",
            help=(
                f"exit 1 when the {bucket} bucket grows by more than N "
                "on any row (signed after - before delta)"
            ),
        )
    parser.add_argument(
        "--output-md",
        type=Path,
        help="also write the rendered output to this file (Markdown, or JSON with --json)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for path in (args.base, args.candidate):
        if not path.is_file():
            parser.error(f"snapshot not found: {path}")
    try:
        base = load_snapshot(args.base)
        candidate = load_snapshot(args.candidate)
        entries = compare(base, candidate)
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    regressions = sum(1 for entry in entries if entry["regression"])
    thresholds = {bucket: getattr(args, f"max_{bucket}_delta") for bucket in BUCKETS}
    breaches = threshold_breaches(entries, thresholds)
    if args.json:
        output = json.dumps(
            {
                "base": args.base.stem,
                "candidate": args.candidate.stem,
                "regressions": regressions,
                "status_transitions": summarize_transitions(entries),
                "entries": entries,
            },
            indent=2,
        ) + "\n"
    else:
        output = render_markdown(entries, args.base.stem, args.candidate.stem)
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(output, encoding="utf-8")
        print(f"wrote: {args.output_md}")
    print(output, end="")
    for breach in breaches:
        print(f"threshold breach: {breach}", file=sys.stderr)
    if breaches:
        return 1
    if args.fail_on_regression and regressions:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
