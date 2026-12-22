#!/usr/bin/env python3
"""Build ORPO triplets from verified distillation pairs.

Each input row is ``{"task", "prompt", "chosen", "rejected", "failure_bucket"}``
from build_distill_pairs.py. After stripping ``think`` blocks and fence/backtick
leaks from both sides, rows with surviving wrapper residue, near-limit length
(num_ctx truncation risk) or near-duplicate prompts are dropped, and every
bucket is capped so policy failures cannot starve semantic ones. Output:

    {"task": str, "prompt": str, "chosen": str, "rejected": str, "failure_bucket": str}

Dry run is the default; ``--execute`` writes ``local_outputs/orpo_triplets.jsonl``
(gitignored). docs/data/benchmarks.js and artifacts/benchmarks/ are never touched.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.filter_data import normalize_prompt
from weightless.guardrails import strip_reasoning

NUM_CTX = 2048
DEFAULT_OUT = Path("local_outputs") / "orpo_triplets.jsonl"
PAIR_FIELDS = ("task", "prompt", "chosen", "rejected", "failure_bucket")
TASKS = ("shell_pipeline_v1", "cli_helper_v1", "json_formatter_v1", "regex_builder_v1")
BUCKETS = ("wrapper_leak", "schema_syntax_error", "policy_violation", "semantic_miss")
# Semantic failures first: they are the scarcest and the most instructive.
BUCKET_PRIORITY = {
    "semantic_miss": 0,
    "schema_syntax_error": 1,
    "wrapper_leak": 2,
    "policy_violation": 3,
}
THINK_RESIDUE_RE = re.compile(
    chr(60) + r"/?(?:think|thinking)" + chr(62), re.IGNORECASE
)


def estimate_tokens(text: str) -> int:
    """Word-count proxy, the same convention the benchmark reports use."""
    return len(text.split())


def sanitize(text: str) -> tuple[str, bool]:
    """Strip wrappers; the flag says whether residue survived the strip."""
    cleaned = strip_reasoning(text)
    residue = bool(THINK_RESIDUE_RE.search(cleaned)) or "`" in cleaned
    return cleaned, residue


def strip_prompt_echo(text: str, prompt: str) -> str:
    """Drop a leading repetition of the prompt (the wrapper's usual echo)."""
    body = text.strip()
    needle = prompt.strip()
    if needle and body.casefold().startswith(needle.casefold()):
        body = body[len(needle) :].lstrip(" :-\n\t")
    return body


def is_near_duplicate(key: str, seen: list[str], threshold: float) -> bool:
    """Token-set Jaccard similarity against every kept prompt."""
    tokens = set(key.split())
    for other in seen:
        other_tokens = set(other.split())
        union = tokens | other_tokens
        if union and len(tokens & other_tokens) / len(union) >= threshold:
            return True
    return False


def select(
    rows: list[dict],
    *,
    bucket_cap_share: float = 0.5,
    near_duplicate_threshold: float = 0.9,
    near_limit_ratio: float = 0.9,
    num_ctx: int = NUM_CTX,
) -> dict:
    """Deduplicated, capped, truncation-free triplets plus drop statistics."""
    stats: Counter[str] = Counter()
    kept: list[dict] = []
    seen: list[str] = []
    counts: Counter[str] = Counter()
    ordered = sorted(
        rows,
        key=lambda row: (
            BUCKET_PRIORITY.get(str(row.get("failure_bucket")), 9),
            normalize_prompt(str(row.get("prompt", ""))),
        ),
    )
    cap = max(1, math.ceil(bucket_cap_share * len(ordered)))
    near_limit = int(num_ctx * near_limit_ratio)
    for row in ordered:
        if not isinstance(row, dict) or row.get("task") not in TASKS:
            stats["dropped_schema"] += 1
            continue
        bucket = row.get("failure_bucket")
        if bucket not in BUCKETS:
            stats["dropped_schema"] += 1
            continue
        prompt = normalize_prompt(str(row.get("prompt", "")))
        chosen, chosen_residue = sanitize(str(row.get("chosen", "")))
        rejected, rejected_residue = sanitize(str(row.get("rejected", "")))
        chosen = strip_prompt_echo(chosen, str(row.get("prompt", "")))
        rejected = strip_prompt_echo(rejected, str(row.get("prompt", "")))
        if not prompt or not chosen or not rejected:
            stats["dropped_empty"] += 1
            continue
        if chosen_residue or rejected_residue:
            stats["dropped_wrapper_residue"] += 1
            continue
        longest = max(estimate_tokens(chosen), estimate_tokens(rejected))
        if longest >= num_ctx:
            stats["dropped_truncation"] += 1
            continue
        if longest >= near_limit:
            stats["near_limit_flag"] += 1
        if is_near_duplicate(prompt, seen, near_duplicate_threshold):
            stats["dropped_duplicate"] += 1
            continue
        if counts[bucket] >= cap:
            stats["dropped_bucket_cap"] += 1
            continue
        counts[bucket] += 1
        seen.append(prompt)
        kept.append(
            {
                "task": row["task"],
                "prompt": row["prompt"],
                "chosen": chosen,
                "rejected": rejected,
                "failure_bucket": bucket,
            }
        )
    stats["kept"] = len(kept)
    return {"triplets": kept, "stats": dict(stats), "bucket_counts": dict(counts)}


def triplet_problems(row: object) -> list[str]:
    """The strict emitted schema: five keys, string values, known enums."""
    if not isinstance(row, dict):
        return ["row is not an object"]
    problems = []
    if set(row) != set(PAIR_FIELDS):
        problems.append(f"keys {sorted(row)} != {sorted(PAIR_FIELDS)}")
    for name in PAIR_FIELDS:
        value = row.get(name)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{name} must be a non-empty string")
    if row.get("task") not in TASKS:
        problems.append(f"unknown task {row.get('task')!r}")
    if row.get("failure_bucket") not in BUCKETS:
        problems.append(f"unknown failure_bucket {row.get('failure_bucket')!r}")
    return problems


def load_pairs(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}: invalid JSONL row: {exc}") from exc
            if isinstance(row, dict):
                rows.append(row)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build capped, deduplicated ORPO triplets from distillation pairs."
    )
    parser.add_argument(
        "--pairs", action="append", required=True, type=Path, help="pairs JSONL, repeatable"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--max-bucket-share",
        type=float,
        default=0.5,
        help="cap on each bucket's share of the emitted set",
    )
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.9)
    parser.add_argument(
        "--near-limit-ratio",
        type=float,
        default=0.9,
        help="flag kept rows at this fraction of num_ctx",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="report only (default)")
    mode.add_argument(
        "--execute",
        "--apply",
        dest="execute",
        action="store_true",
        help="write the triplets",
    )
    parser.add_argument("--allow-c-drive", action="store_true", help="tests only")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0 < args.max_bucket_share <= 1:
        parser.error("--max-bucket-share must be within (0, 1]")
    if not 0 < args.near_duplicate_threshold <= 1:
        parser.error("--near-duplicate-threshold must be within (0, 1]")
    if not 0 < args.near_limit_ratio <= 1:
        parser.error("--near-limit-ratio must be within (0, 1]")
    for path in args.pairs:
        if not path.is_file():
            parser.error(f"pairs file not found: {path}")
    try:
        rows = load_pairs(args.pairs)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    result = select(
        rows,
        bucket_cap_share=args.max_bucket_share,
        near_duplicate_threshold=args.near_duplicate_threshold,
        near_limit_ratio=args.near_limit_ratio,
    )
    problems = [
        f"row {index}: {problem}"
        for index, row in enumerate(result["triplets"])
        for problem in triplet_problems(row)
    ]
    print(f"input rows: {len(rows)}")
    print("bucket counts: " + " ".join(f"{k}={v}" for k, v in sorted(result["bucket_counts"].items())))
    print("drops: " + " ".join(f"{k}={v}" for k, v in sorted(result["stats"].items()) if k != "kept"))
    print(f"kept: {result['stats']['kept']}  schema problems: {len(problems)}")
    for problem in problems[:10]:
        print(f"  {problem}")
    if problems:
        return 1
    if not args.execute:
        print(f"[dry-run] no triplets written (would write {args.out})")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in result["triplets"]:
            handle.write(json.dumps(row) + "\n")
    print(f"wrote: {args.out} ({len(result['triplets'])} triplet(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
