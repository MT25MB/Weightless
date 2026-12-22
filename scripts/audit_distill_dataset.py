#!/usr/bin/env python3
"""Read-only audit of distillation JSONL produced by build_distill_pairs.py.

Flags rows whose ``chosen``/``rejected`` answers are truncated near the
``num_ctx: 2048`` limit, leak ``think`` tags or fences, or duplicate the
prompt text; reports class balance per task and per failure bucket. Exits
non-zero on schema errors or unstripped wrappers. It never writes anything,
so artifacts/benchmarks/ and docs/data/benchmarks.js stay untouched.

Usage:
    python scripts/audit_distill_dataset.py --data D:\\Weightless\\v0.1.0\\data\\distill_pairs\\pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

NUM_CTX = 2048
TASKS = (
    "shell_pipeline_v1",
    "cli_helper_v1",
    "json_formatter_v1",
    "regex_builder_v1",
)
BUCKETS = (
    "wrapper_leak",
    "schema_syntax_error",
    "policy_violation",
    "semantic_miss",
)
PAIR_FIELDS = ("task", "prompt", "chosen", "rejected", "failure_bucket")
THINK_RE = re.compile(chr(60) + r"/?(?:think|thinking)" + chr(62), re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    """Word-count proxy, the same convention the benchmark reports use."""
    return len(text.split())


def schema_problems(row: object, index: int) -> list[str]:
    """The strict pair schema: exactly five non-empty fields with known values."""
    if not isinstance(row, dict):
        return [f"row {index}: not an object"]
    problems = []
    extra = sorted(set(row) - set(PAIR_FIELDS))
    if extra:
        problems.append(f"row {index}: unexpected fields {extra}")
    for name in PAIR_FIELDS:
        value = row.get(name)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"row {index}: {name} must be a non-empty string")
    if row.get("task") not in TASKS:
        problems.append(f"row {index}: unknown task {row.get('task')!r}")
    if row.get("failure_bucket") not in BUCKETS:
        problems.append(f"row {index}: unknown failure_bucket {row.get('failure_bucket')!r}")
    return problems


def row_flags(row: dict, index: int, seen_prompts: dict[str, int]) -> dict[str, list[str]]:
    """Wrapper leaks (fatal) and length/duplication flags (reported only)."""
    leaks: list[str] = []
    truncation: list[str] = []
    duplicates: list[str] = []
    raw_prompt = row.get("prompt")
    prompt = raw_prompt.strip() if isinstance(raw_prompt, str) else ""
    for side in ("chosen", "rejected"):
        raw = row.get(side)
        text = raw if isinstance(raw, str) else ""
        if THINK_RE.search(text):
            leaks.append(f"row {index}: {side} leaks think tags")
        if "`" in text:
            leaks.append(f"row {index}: {side} leaks a fence/backtick")
        tokens = estimate_tokens(text)
        if tokens >= NUM_CTX:
            truncation.append(
                f"row {index}: {side} is {tokens} words, at the num_ctx {NUM_CTX} limit"
            )
        if prompt and prompt.casefold() in text.casefold() and side == "chosen":
            duplicates.append(f"row {index}: chosen repeats the prompt text")
    if row.get("chosen") == row.get("rejected"):
        duplicates.append(f"row {index}: chosen equals rejected")
    key = prompt.casefold()
    if key and key in seen_prompts:
        duplicates.append(f"row {index}: duplicate prompt (also row {seen_prompts[key]})")
    elif key:
        seen_prompts[key] = index
    return {"leaks": leaks, "truncation": truncation, "duplicates": duplicates}


def audit(path: Path) -> dict:
    """Everything the report needs for one JSONL file; reads only."""
    rows: list[dict] = []
    schema_errors: list[str] = []
    leaks: list[str] = []
    truncation: list[str] = []
    duplicates: list[str] = []
    seen_prompts: dict[str, int] = {}
    for index, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            schema_errors.append(f"line {index}: invalid JSON: {exc}")
            continue
        schema_errors.extend(schema_problems(row, index))
        if not isinstance(row, dict):
            continue
        rows.append(row)
        flags = row_flags(row, index, seen_prompts)
        leaks.extend(flags["leaks"])
        truncation.extend(flags["truncation"])
        duplicates.extend(flags["duplicates"])
    return {
        "path": str(path),
        "rows": len(rows),
        "tasks": dict(Counter(row.get("task") for row in rows)),
        "failure_buckets": dict(Counter(row.get("failure_bucket") for row in rows)),
        "schema_errors": schema_errors,
        "wrapper_leaks": leaks,
        "truncation_flags": truncation,
        "duplicate_flags": duplicates,
        "ok": not schema_errors and not leaks,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only audit of distillation JSONL pairs."
    )
    parser.add_argument(
        "--data",
        action="append",
        required=True,
        type=Path,
        help="JSONL file written by build_distill_pairs.py, repeatable",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    reports = []
    for path in args.data:
        if not path.is_file():
            print(f"error: dataset not found: {path}", file=sys.stderr)
            return 1
        reports.append(audit(path))
    for report in reports:
        print(f"path: {report['path']}  rows: {report['rows']}")
        print(
            "tasks: "
            + (" ".join(f"{name}={count}" for name, count in sorted(report["tasks"].items())) or "-")
        )
        print(
            "failure_buckets: "
            + (
                " ".join(
                    f"{name}={count}"
                    for name, count in sorted(report["failure_buckets"].items())
                )
                or "-"
            )
        )
        for label in ("schema_errors", "wrapper_leaks", "truncation_flags", "duplicate_flags"):
            items = report[label]
            print(f"{label}: {len(items)}")
            for item in items[:10]:
                print(f"  {item}")
        print("verdict: " + ("clean" if report["ok"] else "problems found"))
    return 0 if all(report["ok"] for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
