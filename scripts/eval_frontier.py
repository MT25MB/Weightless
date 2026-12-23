#!/usr/bin/env python3
"""Offline, fixture-backed adapter for frontier benchmarks (ifeval_v1 first).

Reuses the repository sanitizer (eval_model.prepare_prediction), the
failure_bucket vocabulary and the paired q4_k_m/q8_0 snapshot shape used by the
held-out harness. gsm8k_v1 and mbpp_v1 stay explicit pending/unmeasured
stubs - they are never coerced to 0 or an estimate.

Usage:
    python scripts/eval_frontier.py --benchmark ifeval_v1 --mock
    python scripts/eval_frontier.py --benchmark ifeval_v1 --paired-candidate q4_k_m=weightless-v6-q4 --paired-candidate q8_0=weightless-v6-q8
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.eval_model import prepare_prediction
from weightless.perf import current_peak_rss_bytes, percentile
from weightless.storage import drive_problems

DEFAULT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "frontier" / "ifeval_v1.jsonl"
DEFAULT_OUT = Path("artifacts") / "benchmarks" / "paired-ifeval-heldout-tier0.json"
DEFAULT_ENDPOINT = "http://127.0.0.1:11434"
NUM_CTX = 2048
ANSWER_BUDGET = 192
MAX_RESPONSE_BYTES = 32 * 1024 * 1024
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
ADAPTERS = ("ifeval_v1",)
STUBS = ("gsm8k_v1", "mbpp_v1")
THINK_RESIDUE_RE = re.compile(
    chr(60) + r"/?(?:think|thinking)" + chr(62), re.IGNORECASE
)


def human_size(count: int) -> str:
    return f"{count / 1024 ** 2:.1f} MiB"


def load_fixture(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row, dict) and row.get("prompt") and row.get("checks"):
            rows.append(row)
    return rows


def check_answer(answer: str, checks: list[dict]) -> tuple[str | None, str]:
    """First failed check and its bucket; (None, '') when every check passes."""
    if THINK_RESIDUE_RE.search(answer) or "`" in answer:
        return "wrapper_residue", "wrapper_leak"
    for check in checks:
        kind = check.get("kind")
        value = check.get("value")
        if value is None and kind in {
            "must_include",
            "must_not_include",
            "forbidden_pattern",
            "max_words",
        }:
            return f"missing_value:{kind}", "schema_syntax_error"
        if kind == "must_include" and str(value) not in answer:
            return f"must_include:{value}", "semantic_miss"
        if kind == "must_not_include" and str(value) in answer:
            return f"must_not_include:{value}", "semantic_miss"
        if kind == "forbidden_pattern" and re.search(str(value), answer):
            return f"forbidden_pattern:{value}", "policy_violation"
        if kind == "max_words":
            limit = int(value) if isinstance(value, (int, str)) else 0
            if len(answer.split()) > limit:
                return f"max_words:{len(answer.split())}>{limit}", "schema_syntax_error"
        if kind == "valid_json":
            try:
                json.loads(answer)
            except (ValueError, RecursionError):
                return "invalid_json", "schema_syntax_error"
    return None, ""


def score_candidate(rows: list[dict], predictor, name: str) -> dict:
    """One candidate's cases and aggregates in the paired snapshot shape."""
    cases = []
    latencies: list[float] = []
    buckets: dict[str, int] = {}
    for row in rows:
        start = time.perf_counter()
        try:
            raw = predictor(row["prompt"])
        except Exception as exc:  # noqa: BLE001 - a broken candidate must not abort the report
            print(f"warning: candidate predictor failed: {exc}", file=sys.stderr)
            raw = ""
        latencies.append((time.perf_counter() - start) * 1000)
        answer = prepare_prediction(raw)
        reason, bucket = check_answer(answer, row["checks"])
        if reason is not None:
            buckets[bucket] = buckets.get(bucket, 0) + 1
        cases.append(
            {
                "prompt": row["prompt"],
                "prediction": answer,
                "gate_reason": reason,
                "failure_bucket": bucket or None,
                "ok": reason is None,
                "latency_ms": latencies[-1],
            }
        )
    failed = sum(1 for case in cases if not case["ok"])
    peak = current_peak_rss_bytes()
    return {
        "candidate": name,
        "total": len(cases),
        "failed": failed,
        "accept_pass_rate": round((len(cases) - failed) / len(cases), 3)
        if cases
        else None,
        "p50_latency_ms": percentile(latencies, 0.50),
        "p95_latency_ms": percentile(latencies, 0.95),
        "peak_rss_bytes": peak,
        "peak_rss_human": human_size(peak) if peak else None,
        "failure_buckets": buckets,
        "cases": cases,
    }


def pending_benchmark(name: str) -> dict:
    """An unrun frontier benchmark: explicit pending with null metrics."""
    entry = {
        "benchmark": name,
        "measured": False,
        "pass_rate": None,
        "p50_latency_ms": None,
        "p95_latency_ms": None,
        "peak_rss_bytes": None,
        "failure_buckets": None,
        "note": "unmeasured: no offline adapter yet",
    }
    if name == "mbpp_v1":
        # AST-only: structural checks are the maximum offline claim.
        entry.update(
            {
                "rate_name": "structural_pass_rate",
                "comparison": "ast_only",
                "functional_pass_rate": None,
                "execution": "not_allowed",
            }
        )
    elif name == "gsm8k_v1":
        entry.update(
            {
                "rate_name": "exact_match",
                "comparison": "exact_rational",
                "float_tolerance": False,
            }
        )
    return entry


def ollama_generate(
    endpoint: str, model: str, prompt: str, timeout: float = 180.0
) -> str:
    """One deterministic teacher-style completion for a local model."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "raw": True,
        "options": {
            "temperature": 0,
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
        raise OSError("endpoint returned a non-object response")
    return str(data.get("response", ""))


def loopback_problem(endpoint: str) -> str | None:
    host = urlparse(endpoint).hostname
    if host is None or host.casefold() not in LOOPBACK_HOSTS:
        return f"endpoint must be loopback (offline only), got {endpoint!r}"
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline, fixture-backed frontier benchmark adapter."
    )
    parser.add_argument("--benchmark", choices=ADAPTERS, default="ifeval_v1")
    parser.add_argument("--data", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument(
        "--paired-candidate", action="append", default=[], metavar="NAME=MODEL"
    )
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--mock", action="store_true", help="echo the fixture answers")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--allow-c-drive", action="store_true", help="tests only")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    problems = drive_problems(args.out)
    if problems and not args.allow_c_drive:
        for item in problems:
            print(f"error: {item}", file=sys.stderr)
        return 2
    if not args.data.is_file():
        print(f"error: fixture not found: {args.data}", file=sys.stderr)
        return 1
    rows = load_fixture(args.data)
    if not rows:
        print(f"error: no frontier rows in {args.data}", file=sys.stderr)
        return 1
    if not args.mock:
        problem = loopback_problem(args.endpoint)
        if problem:
            print(f"error: {problem}", file=sys.stderr)
            return 2
    specs = args.paired_candidate or ["q4_k_m=weightless-v6-q4", "q8_0=weightless-v6-q8"]
    candidates = {}
    for spec in specs:
        name, _, model = spec.partition("=")
        if not name or not model:
            parser.error(f"invalid paired candidate (expected NAME=MODEL): {spec!r}")
        if args.mock:
            answers = {
                row["prompt"]: (row.get("responses") or {}).get(
                    name, row.get("response", "")
                )
                for row in rows
            }
            predictor = lambda prompt, table=answers: table.get(prompt, "")
        else:
            predictor = lambda prompt, m=model: ollama_generate(
                args.endpoint, m, prompt
            )
        candidates[name] = score_candidate(rows, predictor, name)
    payload = {
        "schema_version": 1,
        "generated_by": "scripts/eval_frontier.py",
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mock": bool(args.mock),
        "task_id": args.benchmark,
        "prompts": [str(args.data)],
        "candidates": candidates,
        "pending_benchmarks": {name: pending_benchmark(name) for name in STUBS},
        "pending_tiers": {
            tier: {
                "tier": tier,
                "measured": False,
                "p50_latency_ms": None,
                "p95_latency_ms": None,
                "verifier_pass_rate": None,
                "peak_rss_bytes": None,
            }
            for tier in ("tier1_constrained_cpu", "tier2_extreme_edge")
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for name, candidate in candidates.items():
        print(
            f"{name}: pass={candidate['accept_pass_rate']} "
            f"p50={candidate['p50_latency_ms']:.1f}ms p95={candidate['p95_latency_ms']:.1f}ms "
            f"peak_rss={candidate['peak_rss_human']} buckets={candidate['failure_buckets']}"
        )
    print(
        "pending benchmarks: "
        + ", ".join(f"{name}=unmeasured" for name in STUBS)
    )
    print(f"wrote: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
