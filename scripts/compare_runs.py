#!/usr/bin/env python3
"""Compare two benchmark snapshots and print a Markdown delta table.

Snapshots are the JSON payloads written by sync_site / bench_targets or
eval_model (a dict with ``tiers`` and/or ``candidates``). A cell that either
side does not measure stays ``pending/unmeasured`` - it is never turned into
a number.

Usage:
    python scripts/compare_runs.py --base a.json --candidate b.json
    python scripts/compare_runs.py --base a.json --candidate b.json --output-md diff.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

METRICS = ("p95_latency_ms", "tokens_per_second", "verifier_pass_rate", "peak_rss_bytes")
LABELS = {
    "p95_latency_ms": "p95 (ms)",
    "tokens_per_second": "tok/s",
    "verifier_pass_rate": "pass rate",
    "peak_rss_bytes": "peak RSS (B)",
}


def load_snapshot(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return payload


def rows_by_name(payload: dict) -> dict[str, dict]:
    """Every named tier or candidate row of a snapshot."""
    rows: dict[str, dict] = {}
    for collection in ("tiers", "candidates"):
        for row in payload.get(collection) or []:
            if not isinstance(row, dict):
                continue
            name = row.get("tier") or row.get("name")
            if name:
                rows[str(name)] = row
    return rows


def compare(base: dict, candidate: dict) -> list[dict]:
    """Per-row deltas; any unmeasured or missing side stays pending."""
    base_rows = rows_by_name(base)
    candidate_rows = rows_by_name(candidate)
    entries = []
    for name in sorted(set(base_rows) | set(candidate_rows)):
        left = base_rows.get(name)
        right = candidate_rows.get(name)
        entry: dict = {"name": name, "status": "measured", "note": "", "deltas": {}}
        if left is None or right is None:
            entry["status"] = "pending/unmeasured"
            entry["note"] = "missing in " + ("base" if left is None else "candidate")
            entries.append(entry)
            continue
        if left.get("measured") is not True or right.get("measured") is not True:
            entry["status"] = "pending/unmeasured"
            entry["note"] = "unmeasured on " + (
                "base" if left.get("measured") is not True else "candidate"
            )
            entries.append(entry)
            continue
        for metric in METRICS:
            before = left.get(metric)
            after = right.get(metric)
            if before is None or after is None:
                entry["deltas"][metric] = None
            else:
                entry["deltas"][metric] = round(after - before, 3)
        entries.append(entry)
    return entries


def render_markdown(entries: list[dict], base_name: str, candidate_name: str) -> str:
    lines = [
        f"# Run comparison: `{base_name}` vs `{candidate_name}`",
        "",
        "| Row | " + " | ".join(LABELS[metric] for metric in METRICS) + " | Status |",
        "| --- | " + " | ".join("---:" for _ in METRICS) + " | --- |",
    ]
    for entry in entries:
        if entry["status"] != "measured":
            cells = ["pending/unmeasured"] * len(METRICS)
            lines.append(
                f"| {entry['name']} | " + " | ".join(cells) + f" | {entry['note']} |"
            )
            continue
        cells = []
        for metric in METRICS:
            delta = entry["deltas"].get(metric)
            cells.append("pending/unmeasured" if delta is None else f"{delta:+.1f}")
        lines.append(f"| {entry['name']} | " + " | ".join(cells) + " | measured |")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare two benchmark snapshots as a Markdown delta table."
    )
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output-md", type=Path)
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
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    markdown = render_markdown(
        compare(base, candidate), args.base.stem, args.candidate.stem
    )
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown, encoding="utf-8")
        print(f"wrote: {args.output_md}")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
