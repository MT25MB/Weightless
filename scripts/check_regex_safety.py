#!/usr/bin/env python3
"""Check regex_builder patterns for validity and catastrophic backtracking.

Every pattern is think-stripped first, then checked deterministically:
known high-risk quantifier shapes are flagged BEFORE the pattern is ever run
against samples, invalid syntax is reported, and only risk-free patterns are
matched against the row's positive/negative samples. A structured summary is
written under D:\\Weightless\\v0.1.0 by default.

Row format (JSONL), one pattern per line:
    {"response": "^\\\\d{4}$", "positive": ["2026"], "negative": ["abc"]}
    {"pattern": "(a+)+"}
"response", "pattern" or "regex" names the pattern; samples are optional.

Usage:
    python scripts/check_regex_safety.py --input-path patterns.jsonl
    python scripts/check_regex_safety.py --input-path patterns.jsonl --fail-on-unsafe
    python scripts/check_regex_safety.py --mock --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.generate_data import strip_think_tags

DEFAULT_OUTPUT_DIR = Path(r"D:\Weightless\v0.1.0\reports\regex-safety")
REPORT_NAME = "regex-safety-report.json"
PATTERN_KEYS = ("response", "pattern", "regex")
SAMPLE_KEYS = {"positive": ("positive", "positive_samples"), "negative": ("negative", "negative_samples")}
LT = chr(60)
GT = chr(62)
THINK = LT + "think" + GT + "reasoning" + LT + "/think" + GT

# Deterministic ReDoS heuristics: (code, compiled shape, explanation).
RISK_PATTERNS = (
    (
        "nested_quantifier",
        re.compile(r"\([^()]*[*+][^()]*\)[*+]"),
        "quantified group contains another quantifier, e.g. (a+)+",
    ),
    (
        "quantified_alternation",
        re.compile(r"\([^()]*\|[^()]*\)[*+]"),
        "quantified alternation can backtrack exponentially, e.g. (a|aa)+",
    ),
    (
        "repeated_wildcard",
        re.compile(r"(?:\.\*){2,}"),
        "repeated wildcard quantifiers, e.g. .*.*",
    ),
)

MOCK_CASES: list[dict] = [
    {"pattern": r"^\d{4}-\d{2}-\d{2}$", "positive": ["2026-12-09"], "negative": ["09/12/2026"]},
    {"pattern": r"[unclosed"},
    {"pattern": "(a+)+"},
    {"pattern": "(a|aa)+"},
    {"pattern": r"^\d{4}$", "positive": ["ab12"]},
    {"pattern": THINK + r"^[a-z]+$", "positive": ["abc"], "negative": ["123"]},
]


def risk_codes(pattern: str) -> list[str]:
    return [code for code, shape, _ in RISK_PATTERNS if shape.search(pattern)]


def samples(row: dict, kind: str) -> list[str]:
    for key in SAMPLE_KEYS[kind]:
        value = row.get(key)
        if value is None:
            continue
        items = value if isinstance(value, list) else [value]
        return [str(item) for item in items]
    return []


def check_pattern(raw: str, positive: list[str] | None = None, negative: list[str] | None = None) -> dict:
    """Classify one pattern; risky patterns are never matched against samples."""
    pattern = strip_think_tags(raw)
    base = {"pattern": pattern, "think_stripped": pattern != raw}
    if not pattern:
        return {
            **base,
            "status": "invalid",
            "reason": "empty_response",
            "severity": "medium",
            "risks": [],
        }
    risks = risk_codes(pattern)
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        return {
            **base,
            "status": "invalid",
            "reason": f"invalid_regex: {exc.msg}",
            "severity": "medium",
            "risks": risks,
        }
    if risks:
        return {
            **base,
            "status": "unsafe",
            "reason": risks[0],
            "severity": "high",
            "risks": risks,
        }
    failures = []
    for sample in positive or []:
        if not compiled.search(sample):
            failures.append(f"positive_sample_failed:{sample}")
    for sample in negative or []:
        if compiled.search(sample):
            failures.append(f"negative_sample_matched:{sample}")
    if failures:
        return {
            **base,
            "status": "sample_failed",
            "reason": failures[0],
            "severity": "medium",
            "risks": [],
        }
    return {**base, "status": "valid", "reason": None, "severity": None, "risks": []}


def read_cases(path: Path) -> list[dict]:
    """Pattern rows with line numbers in any parse error."""
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc!s}") from exc
        if not isinstance(row, dict):
            raise TypeError(f"{path}:{line_number}: expected a JSON object")
        pattern = next(
            (row[key] for key in PATTERN_KEYS if isinstance(row.get(key), str)), None
        )
        if pattern is None:
            raise ValueError(
                f"{path}:{line_number}: no pattern in one of {list(PATTERN_KEYS)}"
            )
        rows.append(
            {
                "line": line_number,
                "pattern": pattern,
                "positive": samples(row, "positive"),
                "negative": samples(row, "negative"),
            }
        )
    return rows


def analyze_cases(rows: list[dict]) -> dict:
    results = []
    for row in rows:
        verdict = check_pattern(
            row["pattern"], row.get("positive"), row.get("negative")
        )
        results.append({"line": row.get("line"), **verdict})
    counts = {
        status: sum(1 for result in results if result["status"] == status)
        for status in ("valid", "invalid", "unsafe", "sample_failed")
    }
    risk_codes_seen: dict[str, int] = {}
    for result in results:
        for code in result["risks"]:
            risk_codes_seen[code] = risk_codes_seen.get(code, 0) + 1
    return {
        "rows": len(results),
        **counts,
        "think_stripped": sum(1 for result in results if result["think_stripped"]),
        "risk_codes": dict(sorted(risk_codes_seen.items())),
        "results": results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check regex patterns for validity, ReDoS shapes and sample failures."
    )
    parser.add_argument("--input-path", type=Path, help="JSONL pattern rows")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--fail-on-unsafe",
        action="store_true",
        help="exit 1 when any pattern is unsafe, invalid or fails its samples",
    )
    parser.add_argument("--mock", action="store_true", help="use built-in fixtures")
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.input_path is None and not args.mock:
        parser.error("--input-path is required unless --mock is set")
    if args.input_path is not None and not args.input_path.is_file():
        parser.error(f"input not found: {args.input_path}")
    try:
        rows = (
            read_cases(args.input_path) if args.input_path is not None else list(MOCK_CASES)
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = {
        "input": str(args.input_path) if args.input_path else "mock fixtures",
        "mock": args.mock,
        **analyze_cases(rows),
    }
    for result in summary["results"]:
        marker = {
            "valid": "PASS",
            "invalid": "INVALID",
            "unsafe": "UNSAFE",
            "sample_failed": "SAMPLE",
        }[result["status"]]
        risks = f" risks={result['risks']}" if result["risks"] else ""
        print(
            f"{marker:<8} {result['pattern'][:60]!r:<62} "
            f"{result['reason'] or 'ok'}{risks}"
        )
    print(
        f"{summary['rows']} patterns: {summary['valid']} valid, "
        f"{summary['invalid']} invalid, {summary['unsafe']} unsafe, "
        f"{summary['sample_failed']} sample failure(s); risks: {summary['risk_codes']}"
    )
    if args.dry_run:
        print("[dry-run] no files written")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / REPORT_NAME
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    if args.fail_on_unsafe and (summary["unsafe"] or summary["invalid"] or summary["sample_failed"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
