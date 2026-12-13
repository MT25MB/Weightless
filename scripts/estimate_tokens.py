#!/usr/bin/env python3
"""Estimate token counts for JSONL or plain-text inputs.

Uses the same word-count proxy as bench_targets (no tokenizer dependency) and
optionally a chars/4 estimate, reporting min/median/p95/max per record for
context budgeting before a teacher run. --max-tokens flags individual records
that would not fit num_ctx: 2048.

Usage:
    python scripts/estimate_tokens.py --input-path data.jsonl
    python scripts/estimate_tokens.py --input-path data.jsonl --fields prompt,response --max-tokens 200000
    python scripts/estimate_tokens.py --input-path notes.txt --method chars --json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

DEFAULT_FIELDS = ("prompt", "response")


def estimate_text(text: str, method: str = "words") -> int:
    """A rough token count: whitespace words, or one token per four chars."""
    if method == "chars":
        return math.ceil(len(text) / 4)
    return len(text.split())


def read_rows(path: Path) -> list[dict]:
    """JSONL records, or one text record for a plain-text file."""
    if path.suffix.casefold() == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"{path}: every line must be a JSON object")
            rows.append(row)
        return rows
    return [{"text": path.read_text(encoding="utf-8-sig")}]


def row_text(row: dict, fields: tuple[str, ...]) -> str:
    present = [str(row[name]) for name in fields if row.get(name) is not None]
    if not present:
        return " ".join(str(value) for value in row.values() if isinstance(value, str))
    return "\n".join(present)


def percentile(values: list[int], fraction: float) -> float:
    """Nearest-rank percentile of a non-empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return float(ordered[index])


def analyze(
    rows: list[dict],
    fields: tuple[str, ...],
    method: str = "words",
    max_tokens: int | None = None,
) -> dict:
    per_field = {name: 0 for name in fields}
    totals = []
    for row in rows:
        total = 0
        for name in fields:
            if row.get(name) is None:
                continue
            count = estimate_text(str(row[name]), method)
            per_field[name] += count
            total += count
        if not any(row.get(name) is not None for name in fields):
            total = estimate_text(row_text(row, fields), method)
        totals.append(total)
    return {
        "rows": len(rows),
        "method": method,
        "total": sum(totals),
        "mean": round(sum(totals) / len(totals), 1) if totals else 0.0,
        "min": min(totals) if totals else 0,
        "median": statistics.median(totals) if totals else 0,
        "p95": percentile(totals, 0.95),
        "max": max(totals) if totals else 0,
        "per_field": per_field,
        "over_budget": [
            {"row": index, "tokens": tokens}
            for index, tokens in enumerate(totals, 1)
            if max_tokens is not None and tokens > max_tokens
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Estimate token counts for a data file.")
    parser.add_argument("--input-path", required=True, type=Path)
    parser.add_argument("--fields", default=",".join(DEFAULT_FIELDS))
    parser.add_argument("--method", choices=("words", "chars"), default="words")
    parser.add_argument(
        "--max-tokens",
        type=int,
        help="flag every record over this per-record budget (num_ctx is 2048)",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.input_path.is_file():
        parser.error(f"input not found: {args.input_path}")
    fields = tuple(item.strip() for item in args.fields.split(",") if item.strip())
    try:
        rows = read_rows(args.input_path)
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    summary = {
        "input": str(args.input_path),
        **analyze(rows, fields, args.method, args.max_tokens),
    }

    if args.dry_run:
        print(
            f"[dry-run] {summary['rows']} rows, ~{summary['total']} tokens "
            f"({args.method}); nothing written"
        )
        return 0
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"{summary['input']}: {summary['rows']} rows, ~{summary['total']} tokens "
            f"({args.method}), min {summary['min']}, median {summary['median']}, "
            f"p95 {summary['p95']}, max {summary['max']}"
        )
        for name, count in summary["per_field"].items():
            print(f"  {name:<10} ~{count}")
    if summary["over_budget"]:
        first = summary["over_budget"][0]
        print(
            f"error: record {first['row']}: ~{first['tokens']} tokens "
            f"exceeds the {args.max_tokens} budget "
            f"({len(summary['over_budget'])} record(s) over)",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
