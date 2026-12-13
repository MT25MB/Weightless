#!/usr/bin/env python3
"""Cluster failed eval examples by verifier reason.

Reads an eval report (per_example or results rows) and groups failures by the
reason prefix ("blocked_substring", "test_case_failed", ...), keeping a few
example prompts per cluster. Analysis only: exits 0 unless the report is
unreadable.

Usage:
    python scripts/cluster_eval_failures.py --report artifacts/eval/v6/q4.json
    python scripts/cluster_eval_failures.py --report r.json --top 5 --output clusters.json
    python scripts/cluster_eval_failures.py --report r.json --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MAX_EXAMPLES = 3


def read_report(path: Path) -> list[dict]:
    """Per-example rows from a JSON report or JSONL log."""
    if path.suffix.casefold() == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        return [row for row in rows if isinstance(row, dict)]
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected a JSON object")
    for key in ("per_example", "results"):
        candidate = payload.get(key)
        if isinstance(candidate, list):
            task = payload.get("task_id") or payload.get("task")
            return [
                {**row, "task": row.get("task") or task}
                for row in candidate
                if isinstance(row, dict)
            ]
    raise ValueError(f"{path}: no per_example or results rows")


def failure_reason(row: dict) -> str | None:
    """None when the row passed, otherwise its reason string."""
    if "student_verifier_pass" in row:
        if row["student_verifier_pass"]:
            return None
        return str(row.get("student_verifier_reason") or "verifier_failed")
    guardrail = row.get("guardrail")
    if guardrail is None:
        return None if row.get("pass", True) else "failed"
    return None if guardrail == "pass" else str(guardrail)


def cluster(rows: list[dict], top: int = MAX_EXAMPLES) -> dict:
    """Failure counts by reason prefix, with example prompts."""
    clusters: dict[str, dict] = {}
    failures = 0
    for row in rows:
        reason = failure_reason(row)
        if reason is None:
            continue
        failures += 1
        prefix = reason.split(":", 1)[0]
        entry = clusters.setdefault(prefix, {"count": 0, "reasons": {}, "examples": []})
        entry["count"] += 1
        entry["reasons"][reason] = entry["reasons"].get(reason, 0) + 1
        prompt = str(row.get("prompt", ""))
        if prompt and len(entry["examples"]) < top:
            entry["examples"].append(prompt)
    ranked = {
        name: entry
        for name, entry in sorted(clusters.items(), key=lambda item: (-item[1]["count"], item[0]))
    }
    return {
        "examples": len(rows),
        "failures": failures,
        "pass_rate": round(1 - failures / len(rows), 3) if rows else 0.0,
        "clusters": ranked,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cluster eval failures by reason.")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument(
        "--top", "--top-k", dest="top", type=int, default=MAX_EXAMPLES,
        help="examples per cluster",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.report.is_file():
        parser.error(f"report not found: {args.report}")
    try:
        rows = read_report(args.report)
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    summary = {"report": str(args.report), **cluster(rows, args.top)}
    if args.dry_run:
        print(
            f"[dry-run] {summary['failures']}/{summary['examples']} failures, "
            f"{len(summary['clusters'])} clusters; nothing written"
        )
        return 0
    text = json.dumps(summary, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"report: {args.output}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
