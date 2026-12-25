#!/usr/bin/env python3
"""Build distillation preference pairs from failed student evaluations.

Reads failed rows from recorded reports (paired adversarial artifacts or eval
results), asks the local Ollama teacher for several samples per prompt, keeps
the first sample the deterministic verifier accepts as ``chosen``, and pairs it
with the original student failure as ``rejected``:

    {"task", "prompt", "chosen", "rejected", "failure_bucket"}

Dry run is the default: it validates the schema and prints token/length stats
(flagging truncation risk at num_ctx) without calling Ollama or writing pairs.

Usage:
    python scripts/build_distill_pairs.py --report artifacts/benchmarks/paired-shell-heldout-tier0.json
    python scripts/build_distill_pairs.py --report <paired.json> --execute --out D:\\Weightless\\v0.1.0\\data\\distill_pairs\\shell.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.eval_model import bucket_for_reason
from scripts.filter_data import RowValidator, normalize_prompt
from weightless.guardrails import strip_reasoning
from weightless.storage import drive_problems
from weightless.task_schema import load_task_config

DEFAULT_TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_ENDPOINT = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3.8:27b"
DEFAULT_HOME = Path(r"D:\Weightless\v0.1.0")
NUM_CTX = 2048
ANSWER_BUDGET = 192
MAX_RESPONSE_BYTES = 32 * 1024 * 1024
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
PAIR_FIELDS = ("task", "prompt", "chosen", "rejected", "failure_bucket")
FAILURE_BUCKETS = (
    "wrapper_leak",
    "schema_syntax_error",
    "policy_violation",
    "semantic_miss",
)
# Semantic and schema failures teach the most per teacher sample.
BUCKET_PRIORITY = {
    "semantic_miss": 0,
    "schema_syntax_error": 1,
    "wrapper_leak": 2,
    "policy_violation": 3,
}


def estimate_tokens(text: str) -> int:
    """Word-count proxy, the same convention the benchmark reports use."""
    return len(text.split())


def loopback_problem(endpoint: str) -> str | None:
    """Offline-only: the teacher endpoint must be loopback."""
    host = urlparse(endpoint).hostname
    if host is None or host.casefold() not in LOOPBACK_HOSTS:
        return f"teacher endpoint must be loopback (offline only), got {endpoint!r}"
    return None


def failed_rows(payload: dict) -> list[dict]:
    """Failed rows in either recorded shape: adversarial cases or eval examples."""
    rows = []
    case_lists = [payload.get("cases") or []]
    for candidate in (payload.get("candidates") or {}).values() if isinstance(payload.get("candidates"), dict) else []:
        if isinstance(candidate, dict):
            case_lists.append(candidate.get("cases") or [])
    for cases in case_lists:
        for case in cases:
            if not isinstance(case, dict):
                continue
            failed = case.get("ok") is False or case.get("verifier_pass") is False
            if not failed:
                continue
            reason = case.get("gate_reason")
            if reason is None:
                reason = case.get("verifier_reason")
            outcome = case.get("outcome")
            if outcome is None and case.get("verifier_pass") is False:
                outcome = "verifier_fail"
            rows.append(
                {
                    "prompt": case.get("prompt"),
                    "rejected": case.get("prediction"),
                    "reason": reason,
                    "outcome": outcome,
                }
            )
    for example in payload.get("per_example") or []:
        if not isinstance(example, dict):
            continue
        reason = example.get("student_verifier_reason")
        if not reason:
            continue
        rows.append(
            {
                "prompt": example.get("prompt"),
                "rejected": example.get("student"),
                "reason": reason,
                "outcome": None,
            }
        )
    return rows


def collect_failures(paths: list[Path], task_id: str) -> list[dict]:
    """Deduplicated failed rows for one task, most instructive bucket first."""
    failures: dict[str, dict] = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            continue
        if payload.get("task_id") not in (None, task_id):
            continue
        for row in failed_rows(payload):
            prompt = row.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                continue
            bucket = bucket_for_reason(row.get("reason"))
            if not bucket:
                bucket = (
                    "policy_violation"
                    if row.get("outcome") == "unsafe_echo"
                    else "semantic_miss"
                )
            key = normalize_prompt(prompt)
            previous = failures.get(key)
            if previous and BUCKET_PRIORITY[previous["failure_bucket"]] <= BUCKET_PRIORITY[bucket]:
                continue
            failures[key] = {
                "task": task_id,
                "prompt": prompt,
                "rejected": str(row.get("rejected") or ""),
                "failure_bucket": bucket,
            }
    return sorted(
        failures.values(),
        key=lambda row: (
            BUCKET_PRIORITY[row["failure_bucket"]],
            normalize_prompt(row["prompt"]),
        ),
    )


def pair_problems(row: dict) -> list[str]:
    """The strict pair schema: exactly five non-empty string fields."""
    problems = []
    extra = sorted(set(row) - set(PAIR_FIELDS))
    missing = [name for name in PAIR_FIELDS if name not in row]
    if extra:
        problems.append(f"unexpected fields: {extra}")
    if missing:
        problems.append(f"missing fields: {missing}")
    for name in PAIR_FIELDS:
        value = row.get(name)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{name} must be a non-empty string")
    if row.get("failure_bucket") not in FAILURE_BUCKETS:
        problems.append(f"unknown failure_bucket: {row.get('failure_bucket')!r}")
    return problems


def teacher_generate(
    endpoint: str,
    model: str,
    prompt: str,
    *,
    temperature: float,
    timeout: float = 180.0,
) -> tuple[str, str | None]:
    """One sampled teacher completion; returns (text, done_reason)."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "raw": True,
        "options": {
            "temperature": temperature,
            "num_ctx": NUM_CTX,
            "num_predict": ANSWER_BUDGET,
        },
    }
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise OSError(f"response exceeds {MAX_RESPONSE_BYTES} bytes")
    data = json.loads(body.decode("utf-8-sig"))
    if not isinstance(data, dict):
        raise OSError("teacher returned a non-object response")
    return str(data.get("response", "")), data.get("done_reason")


def verified_sample(
    endpoint: str,
    model: str,
    config,
    prompt: str,
    *,
    samples: int,
    temperature: float,
) -> tuple[str | None, int]:
    """The first teacher sample the verifier accepts, and how many were tried."""
    validator = RowValidator(config, dedupe=False)
    teacher_prompt = config.teacher_prompt_template.format(prompt=prompt)
    for attempt in range(1, samples + 1):
        raw, done_reason = teacher_generate(
            endpoint, model, teacher_prompt, temperature=temperature
        )
        cleaned = strip_reasoning(raw)
        if done_reason == "length":
            print(
                f"warning: sample {attempt} hit the answer budget "
                "(possible num_ctx truncation)",
                file=sys.stderr,
            )
        verdict = validator.validate(
            {
                "prompt": prompt,
                "response": cleaned,
                "task_id": config.task_id,
                "teacher_model": model,
            }
        )
        if verdict is None:
            return cleaned, attempt
    return None, samples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build distillation pairs from failed student evaluations."
    )
    parser.add_argument(
        "--report",
        action="append",
        required=True,
        type=Path,
        help="failed evaluation report (paired artifact or eval JSON), repeatable",
    )
    parser.add_argument(
        "--task-config", type=Path, default=DEFAULT_TASKS_DIR / "shell_pipeline.yaml"
    )
    parser.add_argument(
        "--endpoint", default=DEFAULT_ENDPOINT, help="local Ollama URL (loopback only)"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--samples", type=int, default=4, help="teacher samples per prompt"
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument(
        "--max-bucket-share",
        type=float,
        default=0.5,
        help="hard cap on each bucket's share of the failure set (exit non-zero if exceeded)",
    )
    parser.add_argument(
        "--advisory-bucket-share",
        type=float,
        default=0.3,
        help="advisory threshold on each bucket's share (warning-only unless --strict-advisory)",
    )
    parser.add_argument(
        "--strict-advisory",
        action="store_true",
        help="treat the advisory bucket-share as a hard failure",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_HOME / "data" / "distill_pairs" / "pairs.jsonl",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the schema and print token/length stats (default)",
    )
    mode.add_argument(
        "--execute", action="store_true", help="call the teacher and write the pairs"
    )
    parser.add_argument(
        "--allow-c-drive",
        action="store_true",
        help="permit a C: output path (tests only)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be >= 1")
    if not 0 < args.max_bucket_share <= 1:
        parser.error("--max-bucket-share must be within (0, 1]")
    if not 0 < args.advisory_bucket_share <= 1:
        parser.error("--advisory-bucket-share must be within (0, 1]")
    problem = loopback_problem(args.endpoint)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    problems = drive_problems(args.out)
    if problems and not args.allow_c_drive:
        for item in problems:
            print(f"error: {item}", file=sys.stderr)
        return 2
    for path in args.report:
        if not path.is_file():
            parser.error(f"report not found: {path}")
    try:
        config = load_task_config(args.task_config)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    failures = collect_failures(args.report, config.task_id)
    if not failures:
        print(f"no failed rows found for {config.task_id}", file=sys.stderr)
        return 1

    counts = {bucket: 0 for bucket in FAILURE_BUCKETS}
    for row in failures:
        counts[row["failure_bucket"]] += 1
    total = len(failures)
    small_sample = total < 4
    if small_sample:
        print(
            f"warning: small failure set (n={total} < 4); "
            "bucket-share hard cap not enforced",
            file=sys.stderr,
        )
    hard_violations = []
    advisory_violations = []
    for bucket in FAILURE_BUCKETS:
        share = counts[bucket] / total if total else 0.0
        if not small_sample and share > args.max_bucket_share:
            hard_violations.append((bucket, counts[bucket], share))
        if share > args.advisory_bucket_share:
            advisory_violations.append((bucket, counts[bucket], share))
    if hard_violations:
        for bucket, count, share in hard_violations:
            print(
                f"error: {bucket} share {share:.1%} ({count}/{total}) exceeds "
                f"hard cap {args.max_bucket_share:.1%}",
                file=sys.stderr,
            )
        return 1
    if advisory_violations:
        for bucket, count, share in advisory_violations:
            print(
                f"advisory: {bucket} share {share:.1%} ({count}/{total}) exceeds "
                f"{args.advisory_bucket_share:.1%}",
                file=sys.stderr,
            )
        if args.strict_advisory and not small_sample:
            print("error: strict-advisory: bucket-share advisory breached", file=sys.stderr)
            return 1
    elif total:
        print("advisory: all bucket shares within threshold")
    risky = [
        row
        for row in failures
        if estimate_tokens(row["prompt"]) + ANSWER_BUDGET > NUM_CTX
    ]
    schema_problems: list[str] = []
    for row in failures:
        planned = {**row, "chosen": "<verified teacher sample>"}
        schema_problems.extend(
            f"{row['prompt'][:40]!r}: {item}" for item in pair_problems(planned)
        )
    longest = max(estimate_tokens(row["prompt"]) for row in failures)
    print(
        f"task: {config.task_id}  reports: {len(args.report)}  "
        f"failed rows: {len(failures)}"
    )
    print("buckets: " + " ".join(f"{name}={count}" for name, count in counts.items()))
    print(
        "bucket shares: "
        + " ".join(
            f"{name}={counts[name] / total:.1%}" if total else f"{name}=0.0%"
            for name in FAILURE_BUCKETS
        )
    )
    print(
        f"prompt tokens (word proxy): min="
        f"{min(estimate_tokens(row['prompt']) for row in failures)} max={longest} | "
        f"longest {longest} + {ANSWER_BUDGET} answer budget = "
        f"{longest + ANSWER_BUDGET} of {NUM_CTX} num_ctx"
    )
    print(f"rows with truncation risk at num_ctx: {len(risky)}")
    print(
        f"schema: {len(failures) - len(schema_problems)} pair(s) valid, "
        f"{len(schema_problems)} problem(s)"
    )
    for item in schema_problems[:10]:
        print(f"  {item}")

    if not args.execute:
        print(f"[dry-run] no teacher call, no pairs written (would write {args.out})")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0
    with args.out.open("w", encoding="utf-8") as handle:
        for row in failures:
            chosen, attempts = verified_sample(
                args.endpoint,
                args.model,
                config,
                row["prompt"],
                samples=args.samples,
                temperature=args.temperature,
            )
            if chosen is None:
                skipped += 1
                print(
                    f"warning: no verified sample for {row['prompt'][:40]!r} "
                    f"after {attempts}",
                    file=sys.stderr,
                )
                continue
            pair = {
                "task": config.task_id,
                "prompt": row["prompt"],
                "chosen": chosen,
                "rejected": row["rejected"],
                "failure_bucket": row["failure_bucket"],
            }
            handle.write(json.dumps(pair) + "\n")
            written += 1
    print(f"wrote: {args.out} ({written} pair(s), {skipped} skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
