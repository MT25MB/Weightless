#!/usr/bin/env python3
"""Deterministic JSONL filter for teacher-generated training rows.

Usage:
    python scripts/filter_data.py --in rows.jsonl --out clean.jsonl \
        --rejected rejected.jsonl [--task-config configs/tasks/cli_helper.yaml] [--dry-run]

Exits 0 when every row passes, 1 when at least one row is rejected.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from weightless.task_schema import (  # noqa: E402
    DEFAULT_TASK_CONFIG_PATH,
    TaskConfig,
    ValidationRules,
    load_task_config,
)

REQUIRED_FIELDS = ("prompt", "response", "task_id", "teacher_model")
FENCE_MARKERS = ("```", "~~~")


def normalize_prompt(prompt: str) -> str:
    """Canonical form for deduplication: NFKC, casefold, collapse whitespace."""
    return " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())


def first_token(command: str) -> str:
    """Lowercased first whitespace-delimited token of a command."""
    parts = command.strip().split(maxsplit=1)
    return parts[0].casefold() if parts else ""


class RowValidator:
    """Applies the task config's deterministic rules and tracks prompt duplicates."""

    def __init__(self, config: TaskConfig, *, dedupe: bool = True) -> None:
        self.rules: ValidationRules = config.validation
        self.task_id = config.task_id
        self.dedupe = dedupe
        self.allowed_first_tokens = {
            token.casefold() for token in self.rules.allowed_first_tokens
        }
        self.seen_exact: set[str] = set()
        self.seen_normalized: set[str] = set()

    def validate(self, row: object) -> str | None:
        """Return a reject reason, or None when the row is accepted.

        A row's prompt is recorded only after all other checks pass, so an
        invalid row cannot block a later valid row with the same prompt.
        """
        if not isinstance(row, dict):
            return "invalid_row"
        for key in REQUIRED_FIELDS:
            if key not in row:
                return f"missing_field:{key}"

        prompt, response = row["prompt"], row["response"]
        if not isinstance(prompt, str) or not isinstance(response, str):
            return "invalid_field_type"
        if row["task_id"] != self.task_id:
            return "task_id_mismatch"

        rules = self.rules
        if rules.single_line and ("\n" in response or "\r" in response):
            return "multi_line"
        if any(fence in response for fence in FENCE_MARKERS):
            return "markdown_fence"
        if rules.forbid_backticks and "`" in response:
            return "backtick"
        if len(response) > rules.max_chars:
            return "too_long"

        lowered = response.casefold()
        for blocked in rules.blocked_substrings:
            if blocked.casefold() in lowered:
                return f"blocked_substring:{blocked}"
        if first_token(response) not in self.allowed_first_tokens:
            return "disallowed_first_token"

        if self.dedupe:
            if prompt in self.seen_exact:
                return "duplicate_prompt_exact"
            normalized = normalize_prompt(prompt)
            if normalized in self.seen_normalized:
                return "duplicate_prompt_normalized"

            self.seen_exact.add(prompt)
            self.seen_normalized.add(normalized)
        return None


@dataclass
class FilterSummary:
    total: int = 0
    passed: int = 0
    rejected: int = 0
    reasons: Counter[str] = field(default_factory=Counter)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 1.0

    def summary_text(self) -> str:
        lines = [
            f"rows={self.total} passed={self.passed} rejected={self.rejected} "
            f"pass_rate={self.pass_rate:.1%}",
            f"status: {'PASS' if self.rejected == 0 else 'FAIL'}",
        ]
        if self.reasons:
            detail = ", ".join(f"{key}={count}" for key, count in sorted(self.reasons.items()))
            lines.append(f"reject_reasons: {detail}")
        return "\n".join(lines)


def filter_rows(
    rows: Iterable[object], validator: RowValidator
) -> tuple[list[object], list[dict]]:
    """Filter in-memory rows; returns (accepted, rejected-with-reason)."""
    accepted: list[object] = []
    rejected: list[dict] = []
    for row in rows:
        reason = validator.validate(row)
        if reason is None:
            accepted.append(row)
        else:
            rejected.append(
                {**row, "reject_reason": reason}
                if isinstance(row, dict)
                else {"row": row, "reject_reason": reason}
            )
    return accepted, rejected


def _write_jsonl(path: Path, rows: Iterable[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def filter_jsonl(
    input_path: Path,
    validator: RowValidator,
    out_path: Path | None = None,
    rejected_path: Path | None = None,
    dry_run: bool = False,
) -> FilterSummary:
    """Read a JSONL file, filter it, optionally write both outputs, summarize."""
    accepted: list[object] = []
    rejected: list[dict] = []
    reasons: Counter[str] = Counter()
    total = 0

    for line_number, line in enumerate(
        input_path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        if not line.strip():
            continue
        total += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            reason = "invalid_json"
            rejected.append({"line": line_number, "raw": line, "reject_reason": reason})
            reasons[reason] += 1
            continue

        reason = validator.validate(row)
        if reason is None:
            accepted.append(row)
        else:
            rejected.append(
                {**row, "reject_reason": reason}
                if isinstance(row, dict)
                else {"row": row, "reject_reason": reason}
            )
            reasons[reason] += 1

    summary = FilterSummary(total, len(accepted), len(rejected), reasons)
    if not dry_run:
        if out_path is not None:
            _write_jsonl(out_path, accepted)
        if rejected_path is not None:
            _write_jsonl(rejected_path, rejected)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Filter teacher-generated JSONL rows with deterministic task rules.",
        epilog="Exit code: 0 if all rows pass, 1 if any row is rejected.",
    )
    parser.add_argument("--in", dest="input", required=True, type=Path, help="input JSONL file")
    parser.add_argument("--out", type=Path, help="JSONL file for accepted rows")
    parser.add_argument("--rejected", type=Path, help="JSONL file for rejected rows")
    parser.add_argument(
        "--task-config",
        type=Path,
        default=DEFAULT_TASK_CONFIG_PATH,
        help="task YAML defining the validation rules",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="validate and report without writing files"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")
    if not args.dry_run and (args.out is None or args.rejected is None):
        parser.error("--out and --rejected are required unless --dry-run is set")

    config = load_task_config(args.task_config)
    summary = filter_jsonl(
        args.input,
        RowValidator(config),
        out_path=args.out,
        rejected_path=args.rejected,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print("[dry-run] no files written")
    print(summary.summary_text())
    return 0 if summary.rejected == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
