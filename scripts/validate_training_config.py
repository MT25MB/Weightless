#!/usr/bin/env python3
"""Validate an offline ORPO/QLoRA training config (strictly read-only).

Checks the required sections, positive/finite hyperparameters, explicit
masking rules, the num_ctx: 2048 sequence ceiling, canonical failure-bucket
coverage, and output targets scoped to the gitignored local_outputs/runs/
tree - rejecting C: writes, weight paths and ledger targets. It never writes
anything, so artifacts/benchmarks/ and docs/data/benchmarks.js stay untouched.

Usage:
    python scripts/validate_training_config.py configs/training/orpo_qlora_v0_4.json
    python scripts/validate_training_config.py <config.json> --format json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

BUCKETS = (
    "wrapper_leak",
    "schema_syntax_error",
    "policy_violation",
    "semantic_miss",
)
NUM_CTX = 2048
REQUIRED_SECTIONS = (
    "input",
    "sequence",
    "masking",
    "qlora",
    "orpo",
    "optim",
    "determinism",
    "output",
    "invariants",
)
MASKING_FIELDS = ("prompt_tokens", "padding", "sft_term", "orpo_term")
WEIGHT_RE = re.compile(r"\.(gguf|safetensors|bin|pt)$", re.IGNORECASE)
C_DRIVE_RE = re.compile(r"(?<![A-Za-z])[Cc]:[\\/]")
FORBIDDEN_TARGETS = (
    "artifacts/benchmarks",
    "docs/data/benchmarks.js",
)
OUTPUT_PREFIX = "local_outputs/runs/"


def lookup(payload: dict, *paths: str):
    """First non-None value among dotted paths."""
    for path in paths:
        value: object = payload
        for part in path.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        if value is not None:
            return value
    return None


def string_values(node):
    """Every string in a nested config value."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from string_values(value)
    elif isinstance(node, list):
        for value in node:
            yield from string_values(value)


def positive_problem(payload: dict, path: str, *alternates: str) -> str | None:
    value = lookup(payload, path, *alternates)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{path} must be a number"
    if not math.isfinite(value) or value <= 0:
        return f"{path} must be finite and positive, got {value!r}"
    return None


def validate(payload: object) -> list[str]:
    """Every schema or policy problem in one training config."""
    if not isinstance(payload, dict):
        return ["config is not a JSON object"]
    problems: list[str] = []
    for section in REQUIRED_SECTIONS:
        if not isinstance(payload.get(section), dict):
            problems.append(f"missing required section: {section}")
    if problems:
        return problems

    for path, *alternates in (
        ("qlora.lora_r", "qlora.lora_rank"),
        ("qlora.lora_alpha",),
        ("orpo.beta", "orpo.lambda_orpo"),
        ("optim.learning_rate",),
        ("optim.grad_accum",),
    ):
        problem = positive_problem(payload, path, *alternates)
        if problem:
            problems.append(problem)
    seed = lookup(payload, "determinism.seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        problems.append(f"determinism.seed must be a non-negative integer, got {seed!r}")

    masking = payload["masking"]
    for field_name in MASKING_FIELDS:
        value = masking.get(field_name)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"masking.{field_name} must state its rule")

    sequence = payload["sequence"]
    num_ctx = sequence.get("num_ctx")
    max_seq_len = sequence.get("max_seq_len")
    answer_budget = sequence.get("answer_budget")
    if num_ctx != NUM_CTX:
        problems.append(f"sequence.num_ctx must be {NUM_CTX}, got {num_ctx!r}")
    if not all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in (max_seq_len, answer_budget)
    ):
        problems.append("sequence.max_seq_len and sequence.answer_budget must be numbers")
    elif max_seq_len > num_ctx - 2 * answer_budget:
        problems.append(
            f"sequence.max_seq_len {max_seq_len} exceeds the num_ctx ceiling "
            f"{num_ctx} - 2 * {answer_budget} = {num_ctx - 2 * answer_budget}"
        )

    declared = payload["input"].get("failure_buckets")
    if not isinstance(declared, list) or set(declared) != set(BUCKETS):
        problems.append(
            f"input.failure_buckets must cover exactly {list(BUCKETS)}, got {declared!r}"
        )

    root = str((payload["output"] or {}).get("root") or "").replace("\\", "/")
    if not root.startswith(OUTPUT_PREFIX):
        problems.append(f"output.root must start with {OUTPUT_PREFIX}, got {root!r}")

    for target in string_values({"input": payload["input"], "output": payload["output"]}):
        normalized = target.replace("\\", "/")
        if C_DRIVE_RE.search(target):
            problems.append(f"target routes to C: ({target})")
        if WEIGHT_RE.search(target):
            problems.append(f"target references a weight file ({target})")
        for forbidden in FORBIDDEN_TARGETS:
            if forbidden in normalized:
                problems.append(f"target points at the ledger ({target})")

    invariants = payload["invariants"]
    if invariants.get("pending_rows") != "immutable":
        problems.append("invariants.pending_rows must be 'immutable'")
    for flag in ("weights_in_git", "writes_to_c_drive", "mutates_benchmarks", "mutates_site_data"):
        if invariants.get(flag) is not False:
            problems.append(f"invariants.{flag} must be false")
    return problems


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate an offline ORPO/QLoRA training config (read-only)."
    )
    parser.add_argument("config", nargs="?", type=Path, help="training config JSON")
    parser.add_argument(
        "--config", dest="config_option", type=Path, help="alias for the positional path"
    )
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    path = args.config_option or args.config
    if path is None:
        parser.error("a training config path is required")
    args.config = path
    if not args.config.is_file():
        print(f"error: config not found: {args.config}", file=sys.stderr)
        return 1
    try:
        payload = json.loads(args.config.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        print(f"error: {args.config}: {exc}", file=sys.stderr)
        return 1
    problems = validate(payload)
    if args.format == "json":
        print(json.dumps({"config": str(args.config), "ok": not problems, "problems": problems}, indent=2))
    else:
        print(f"config: {args.config}")
        for problem in problems:
            print(f"  [error] {problem}")
        print("valid" if not problems else f"invalid: {len(problems)} problem(s)")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
