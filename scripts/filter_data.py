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
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import TypeVar

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from weightless.guardrails import split_pipeline, unquoted_operator
from weightless.storage import drive_problems
from weightless.task_schema import (
    DEFAULT_TASK_CONFIG_PATH,
    TaskConfig,
    ValidationRules,
    load_task_config,
)

REQUIRED_FIELDS = ("prompt", "response", "task_id", "teacher_model")
DEFAULT_NEAR_DUPLICATE_THRESHOLD = 0.9
DEDUP_REASONS = (
    "duplicate_prompt_exact",
    "duplicate_prompt_normalized",
    "near_duplicate_prompt",
    "duplicate_response",
)
TRIAGE_CATEGORIES = (
    "empty",
    "format",
    "thinking_leak",
    "malformed_json",
    "invalid_regex",
    "unsafe",
    "duplicate",
    "other",
)


def classify_reason(reason: str) -> str:
    """Group a verifier reason into a readable failure category."""
    base = reason.split(":", 1)[0]
    if base == "empty_response":
        return "empty"
    if base in {"multi_line", "markdown_fence", "backtick", "too_long", "control_character"}:
        return "format"
    if base in {"multiple_statements", "unbalanced_parens", "unbalanced_quotes", "missing_select", "missing_from"}:
        return "format"
    if base in {"not_a_pipeline", "empty_stage", "redirection", "shell_chaining", "unbalanced_quotes"}:
        return "format"
    if base == "thinking_leak":
        return "thinking_leak"
    if base in {
        "invalid_json",
        "json_not_object",
        "duplicate_key",
        "missing_key",
        "wrong_type",
        "extra_key",
    }:
        return "malformed_json"
    if base in {"invalid_regex", "test_case_failed", "invalid_test_cases"}:
        return "invalid_regex"
    if base in {"blocked_substring", "disallowed_first_token"}:
        return "unsafe"
    if base.startswith("duplicate_") or base == "near_duplicate_prompt":
        return "duplicate"
    return "other"
FENCE_MARKERS = ("```", "~~~")
# C0 controls (except tab/newline/CR) and DEL: never legitimate in a one-line answer.
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
THINK_RESIDUE_RE = re.compile(
    chr(60) + r"/?(?:think|thinking)" + chr(62), re.IGNORECASE
)
RowT = TypeVar("RowT")


VARIANT_SUFFIX_RE = re.compile(r"\s*\[variant \d+\]\s*$")


def normalize_prompt(prompt: str) -> str:
    """Canonical form for deduplication: NFKC, casefold, collapse whitespace.

    A generation variant suffix ("[variant 2]") is dropped: it is a repeat of
    the same prompt, not a different one.
    """
    text = " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())
    return VARIANT_SUFFIX_RE.sub("", text).strip()


def first_token(command: str) -> str:
    """Lowercased first whitespace-delimited token of a command."""
    parts = command.strip().split(maxsplit=1)
    return parts[0].casefold() if parts else ""


def _format_reason(response: str, rules: ValidationRules) -> str | None:
    """Checks shared by every task: emptiness, think leaks, one line, fences, length."""
    if not response.strip():
        return "empty_response"
    if CONTROL_CHARS_RE.search(response):
        return "control_character"
    if THINK_RESIDUE_RE.search(response):
        return "thinking_leak"
    if rules.single_line and ("\n" in response or "\r" in response):
        return "multi_line"
    if any(fence in response for fence in FENCE_MARKERS):
        return "markdown_fence"
    if rules.forbid_backticks and "`" in response:
        return "backtick"
    if len(response) > rules.max_chars:
        return "too_long"
    return None


def _blocked_reason(response: str, rules: ValidationRules) -> str | None:
    lowered = response.casefold()
    for blocked in rules.blocked_substrings:
        if blocked.casefold() in lowered:
            return f"blocked_substring:{blocked}"
    return None


JSON_TYPE_CHECKS = {
    "str": lambda value: isinstance(value, str),
    "int": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "float": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
    "bool": lambda value: isinstance(value, bool),
    "list": lambda value: isinstance(value, list),
    "dict": lambda value: isinstance(value, dict),
    "null": lambda value: value is None,
}


class ShellCommandChecker:
    """One-line shell command: format, safety, and an allow-listed first token."""

    def __init__(self, rules: ValidationRules) -> None:
        self.rules = rules
        self.allowed_first_tokens = {token.casefold() for token in rules.allowed_first_tokens}

    def check(self, response: str) -> str | None:
        reason = _format_reason(response, self.rules) or _blocked_reason(
            response, self.rules
        )
        if reason is not None:
            return reason
        if CHAIN_RE.search(response):
            return "shell_chaining"
        if first_token(response) not in self.allowed_first_tokens:
            return "disallowed_first_token"
        return None


class _DuplicateKey(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def _reject_constant(value: str) -> None:
    """Strict JSON has no NaN or Infinity."""
    raise ValueError(f"non-standard JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    """Reject duplicate object keys instead of silently keeping the last one."""
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey(key)
        result[key] = value
    return result


class JsonOutputChecker:
    """One-line JSON object with required keys, value types, and a strict schema."""

    def __init__(self, rules: ValidationRules) -> None:
        self.rules = rules

    def check(self, response: str) -> str | None:
        reason = _format_reason(response, self.rules) or _blocked_reason(
            response, self.rules
        )
        if reason is not None:
            return reason
        try:
            payload = json.loads(
                response,
                parse_constant=_reject_constant,
                object_pairs_hook=_unique_object,
            )
        except _DuplicateKey as exc:
            return f"duplicate_key:{exc.key}"
        except (json.JSONDecodeError, ValueError, RecursionError):
            # RecursionError: deeply nested input exceeds the decoder's limit.
            return "invalid_json"
        if not isinstance(payload, dict):
            return "json_not_object"

        for key in self.rules.required_keys:
            if key not in payload:
                return f"missing_key:{key}"
        for key, expected in self.rules.key_types.items():
            if key in payload and not JSON_TYPE_CHECKS[expected](payload[key]):
                return f"wrong_type:{key}"
        if not self.rules.allow_extra_keys:
            allowed = set(self.rules.required_keys) | set(self.rules.key_types)
            extra = sorted(set(payload) - allowed)
            if extra:
                return f"extra_key:{extra[0]}"
        return None


def check_regex_cases(
    pattern: re.Pattern, cases: list[tuple[str, bool]]
) -> str | None:
    """Assert each (input, expected) pair with re.search."""
    for text, expected in cases:
        if bool(pattern.search(text)) is not expected:
            return f"test_case_failed:{text}"
    return None


CODE_SHAPE_RE = re.compile(r"^[A-Za-z_]\w*\([^)]*[\"']")
# Unescaped shell chaining: \; (as in find -exec) stays allowed.
CHAIN_RE = re.compile(r"(?<!\\)(?:;|&&|\|\||\$\()")
# A quantified group whose body is itself quantified, e.g. (a+)+ or (.*)*.
NESTED_QUANTIFIER_RE = re.compile(r"\([^()]*[*+][^()]*\)[*+]")


class RegexPatternChecker:
    """One-line regex that compiles and satisfies the task's example cases."""

    def __init__(self, rules: ValidationRules) -> None:
        self.rules = rules

    def check(self, response: str) -> str | None:
        reason = _format_reason(response, self.rules) or _blocked_reason(
            response, self.rules
        )
        if reason is not None:
            return reason
        # A call such as regex_replace(text, "pattern", ".*") compiles as a
        # regex but is code, not a pattern.
        if CODE_SHAPE_RE.match(response) and "," in response:
            return "looks_like_code"
        if NESTED_QUANTIFIER_RE.search(response):
            return "catastrophic_backtracking"
        try:
            pattern = re.compile(response)
        except (re.error, OverflowError):
            return "invalid_regex"
        return check_regex_cases(
            pattern, [(case.input, case.match) for case in self.rules.test_cases]
        )


class SqlQueryChecker:
    """One read-only SQL statement: format, blocked keywords and structure."""

    def __init__(self, rules: ValidationRules) -> None:
        self.rules = rules
        self.allowed_first_tokens = {token.casefold() for token in rules.allowed_first_tokens}

    def check(self, response: str) -> str | None:
        reason = _format_reason(response, self.rules) or _blocked_reason(
            response, self.rules
        )
        if reason is not None:
            return reason
        lowered = response.casefold()
        if ";" in response.rstrip(";"):
            return "multiple_statements"
        if response.count("(") != response.count(")"):
            return "unbalanced_parens"
        if response.count("'") % 2 or response.count('"') % 2:
            return "unbalanced_quotes"
        if first_token(response) not in self.allowed_first_tokens:
            return "disallowed_first_token"
        if "select" not in lowered:
            return "missing_select"
        if "from" not in lowered:
            return "missing_from"
        return None


class IdentityChecker:
    """Identity check: single-line text containing the required phrase,
    with no forbidden substrings or identity leaks."""
    
    def __init__(self, rules: ValidationRules) -> None:
        self.rules = rules

    def check(self, response: str) -> str | None:
        if not response.strip():
            return "empty_response"
        if CONTROL_CHARS_RE.search(response):
            return "control_character"
        if "\n" in response or "\r" in response:
            return "multi_line"
        if "`" in response:
            return "backtick_present"
        lowered = response.casefold()
        phrase = "Weightless LLM based on a Qwen model"
        if phrase.casefold() not in lowered:
            return "missing_phrase"
        forbidden = (
            "openai",
            "anthropic",
            "google",
            "meta",
            "llama",
            "mistral",
            "cohere",
            "ai21",
            "stable diffusion",
            "midjourney",
        )
        for fb in forbidden:
            if fb.casefold() in lowered:
                return f"forbidden_substring:{fb}"
        return None


class ShellPipelineChecker:
    """One-line POSIX pipeline: format, blocked tokens, per-stage allow-list."""

    def __init__(self, rules: ValidationRules) -> None:
        self.rules = rules
        self.allowed_first_tokens = {token.casefold() for token in rules.allowed_first_tokens}

    def check(self, response: str) -> str | None:
        reason = _format_reason(response, self.rules) or _blocked_reason(
            response, self.rules
        )
        if reason is not None:
            return reason
        if CHAIN_RE.search(response):
            for marker in (";", "&&", "||", "`", "$("):
                if marker in response:
                    return f"shell_chaining:{marker}"
            return "shell_chaining"
        if unquoted_operator(response) is not None:
            return "redirection"
        stages = split_pipeline(response)
        if stages is None:
            return "unbalanced_quotes"
        if len(stages) < 2:
            return "not_a_pipeline"
        for stage in stages:
            if not stage:
                return "empty_stage"
            if first_token(stage) not in self.allowed_first_tokens:
                return "disallowed_first_token"
        return None


ResponseChecker = (
    ShellCommandChecker
    | JsonOutputChecker
    | RegexPatternChecker
    | SqlQueryChecker
    | ShellPipelineChecker
    | IdentityChecker
)
CHECKERS: dict[
    str,
    type[
        ShellCommandChecker
        | JsonOutputChecker
        | RegexPatternChecker
        | SqlQueryChecker
        | ShellPipelineChecker
        | IdentityChecker
    ],
] = {
    "shell": ShellCommandChecker,
    "json": JsonOutputChecker,
    "regex": RegexPatternChecker,
    "sql": SqlQueryChecker,
    "shell_pipeline": ShellPipelineChecker,
    "identity": IdentityChecker,
}


def split_overlap(splits: dict[str, list[str]]) -> dict:
    """Pairwise overlap report for named prompt lists.

    Each pair gets its exact overlap count and the highest similarity ratio,
    so a near-duplicate that escaped exact dedupe is visible too.
    """
    normalized = {
        name: [normalize_prompt(prompt) for prompt in prompts]
        for name, prompts in splits.items()
    }
    report: dict[str, dict] = {}
    names = list(normalized)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            nearest = 0.0
            for left in normalized[first]:
                for right in normalized[second]:
                    nearest = max(nearest, SequenceMatcher(None, left, right).ratio())
            report[f"{first} & {second}"] = {
                "exact": len(set(normalized[first]) & set(normalized[second])),
                "nearest": round(nearest, 3),
            }
    return report


class RowValidator:
    """Applies the task config's deterministic rules and tracks prompt duplicates.

    The response checker is chosen by TaskConfig.task_type: shell commands and
    JSON objects share the format and safety checks but differ afterwards.
    """

    def __init__(
        self,
        config: TaskConfig,
        *,
        dedupe: bool = True,
        near_duplicate_threshold: float | None = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
        dedupe_outputs: bool = False,
    ) -> None:
        self.rules: ValidationRules = config.validation
        self.task_id = config.task_id
        self.task_type = config.task_type
        self.dedupe = dedupe
        self.near_duplicate_threshold = near_duplicate_threshold
        self.dedupe_outputs = dedupe_outputs
        self.checker: ResponseChecker = CHECKERS[self.task_type](self.rules)
        self.seen_exact: set[str] = set()
        self.seen_normalized: set[str] = set()
        self.seen_responses: set[str] = set()
        self._seen_prompts: list[str] = []
        self._token_index: dict[str, set[int]] = {}

    def _near_duplicate(self, normalized: str) -> bool:
        """Compare with prompts sharing a token, then record this one."""
        threshold = self.near_duplicate_threshold
        if threshold is None:
            return False
        tokens = set(re.findall(r"\w+", normalized))
        candidates: set[int] = set()
        for token in tokens:
            candidates.update(self._token_index.get(token, ()))
        for index in candidates:
            ratio = SequenceMatcher(None, normalized, self._seen_prompts[index]).ratio()
            if ratio >= threshold:
                return True
        index = len(self._seen_prompts)
        self._seen_prompts.append(normalized)
        for token in tokens:
            self._token_index.setdefault(token, set()).add(index)
        return False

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
        if not prompt.strip():
            return "empty_prompt"
        if row["task_id"] != self.task_id:
            return "task_id_mismatch"

        reason = self.checker.check(response)
        if reason is not None:
            return reason

        if self.task_type == "regex" and "test_cases" in row:
            cases = row["test_cases"]
            if not isinstance(cases, list) or not all(
                isinstance(case, dict)
                and isinstance(case.get("input"), str)
                and isinstance(case.get("match"), bool)
                for case in cases
            ):
                return "invalid_test_cases"
            try:
                pattern = re.compile(response)
            except re.error:
                return "invalid_regex"
            reason = check_regex_cases(
                pattern, [(case["input"], case["match"]) for case in cases]
            )
            if reason is not None:
                return reason

        if self.dedupe:
            if prompt in self.seen_exact:
                return "duplicate_prompt_exact"
            normalized = normalize_prompt(prompt)
            if normalized in self.seen_normalized:
                return "duplicate_prompt_normalized"
            response_key = normalize_prompt(response)
            if self.dedupe_outputs and response_key in self.seen_responses:
                return "duplicate_response"
            if self._near_duplicate(normalized):
                return "near_duplicate_prompt"

            self.seen_exact.add(prompt)
            self.seen_normalized.add(normalized)
            if self.dedupe_outputs:
                self.seen_responses.add(response_key)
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
            (
                f"rows={self.total} passed={self.passed} rejected={self.rejected} "
                f"pass_rate={self.pass_rate:.1%}"
            ),
            f"status: {'PASS' if self.rejected == 0 else 'FAIL'}",
        ]
        if self.reasons:
            detail = ", ".join(f"{key}={count}" for key, count in sorted(self.reasons.items()))
            lines.append(f"reject_reasons: {detail}")
        lines.append(self.dedup_text())
        return "\n".join(lines)

    def dedup_text(self) -> str:
        """Explicit duplicate counters, including zeros."""
        counts = ", ".join(
            f"{reason}={self.reasons.get(reason, 0)}" for reason in DEDUP_REASONS
        )
        return f"dedup: {counts}"

    def triage_text(self, limit: int = 3) -> str:
        """Group rejections by failure category with example reasons."""
        grouped: dict[str, Counter[str]] = {}
        for reason, count in self.reasons.items():
            grouped.setdefault(classify_reason(reason), Counter())[reason] += count
        if not grouped:
            return "triage: no rejections"
        lines = ["triage:"]
        for category in TRIAGE_CATEGORIES:
            reasons = grouped.get(category)
            if not reasons:
                continue
            detail = ", ".join(
                f"{reason}={count}" for reason, count in reasons.most_common(limit)
            )
            lines.append(f"  {category}: {sum(reasons.values())} ({detail})")
        return "\n".join(lines)


def filter_rows(
    rows: Iterable[RowT], validator: RowValidator
) -> tuple[list[RowT], list[dict]]:
    """Filter in-memory rows; returns (accepted, rejected-with-reason)."""
    accepted: list[RowT] = []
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
        except (json.JSONDecodeError, RecursionError):
            invalid_reason = "invalid_json"
            rejected.append(
                {"line": line_number, "raw": line, "reject_reason": invalid_reason}
            )
            reasons[invalid_reason] += 1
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
    parser.add_argument(
        "--near-duplicates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="reject near-duplicate prompts (default: on)",
    )
    parser.add_argument(
        "--near-duplicate-threshold",
        type=float,
        default=DEFAULT_NEAR_DUPLICATE_THRESHOLD,
        help="similarity ratio from 0 to 1 for near-duplicate prompts",
    )
    parser.add_argument(
        "--dedupe-outputs",
        action="store_true",
        help="also reject an exactly repeated response",
    )
    parser.add_argument(
        "--triage",
        action="store_true",
        help="group rejections by failure category",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        help="write keep/reject counts, reasons and triage as JSON",
    )
    parser.add_argument(
        "--allow-c-drive",
        action="store_true",
        help="permit a C: output path (offline tests only; the storage policy is D:-only)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")
    if not args.dry_run and (args.out is None or args.rejected is None):
        parser.error("--out and --rejected are required unless --dry-run is set")
    if not 0 < args.near_duplicate_threshold <= 1:
        parser.error("--near-duplicate-threshold must be in (0, 1]")
    path_problems = [
        problem
        for path in (args.out, args.rejected)
        if path is not None
        for problem in drive_problems(path)
    ]
    if path_problems and not args.allow_c_drive:
        if args.dry_run:
            print(
                f"dry-run: {path_problems[0]} allowed (nothing is written)",
                file=sys.stderr,
            )
        else:
            parser.error(
                "; ".join(path_problems)
                + " (filtered datasets belong on D:\\Weightless\\v0.1.0)"
            )

    config = load_task_config(args.task_config)
    summary = filter_jsonl(
        args.input,
        RowValidator(
            config,
            near_duplicate_threshold=(
                args.near_duplicate_threshold if args.near_duplicates else None
            ),
            dedupe_outputs=args.dedupe_outputs,
        ),
        out_path=args.out,
        rejected_path=args.rejected,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print("[dry-run] no files written")
    print(summary.summary_text())
    if args.triage:
        print(summary.triage_text())
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(
            json.dumps(
                {
                    "total": summary.total,
                    "passed": summary.passed,
                    "rejected": summary.rejected,
                    "pass_rate": summary.pass_rate,
                    "reasons": dict(sorted(summary.reasons.items())),
                    "dedup": {
                        reason: summary.reasons.get(reason, 0)
                        for reason in DEDUP_REASONS
                    },
                    "triage": {
                        category: sum(
                            count
                            for reason, count in summary.reasons.items()
                            if classify_reason(reason) == category
                        )
                        for category in TRIAGE_CATEGORIES
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"summary: {args.summary_out}")
    return 0 if summary.rejected == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
