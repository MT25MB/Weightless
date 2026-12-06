#!/usr/bin/env python3
"""Benchmark a packed student against the hardware tiers in configs/targets.yaml.

Measures artifact size, peak RSS, p95 latency, approximate tokens/sec and task
pass rate, then writes a Markdown report and a JSON summary. Injectable samplers
keep tests fast and offline.

Usage:
    python scripts/bench_targets.py --model-path artifacts/student-q4 \
        --test-data data/test.jsonl --mock --out-md reports/bench.md \
        --out-json reports/bench.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import eval_model as em  # noqa: E402
from scripts.export_quant import artifact_size, human_size  # noqa: E402
from scripts.filter_data import RowValidator, filter_rows  # noqa: E402
from weightless.task_schema import (  # noqa: E402
    DEFAULT_TARGETS_CONFIG_PATH,
    DEFAULT_TASK_CONFIG_PATH,
    HardwareTier,
    TaskConfig,
    load_targets_config,
    load_task_config,
)

DEFAULT_ENDPOINT = "http://localhost:11434"
Clock = Callable[[], float]
Predictor = Callable[[str], str]


def current_peak_rss_bytes() -> int:
    """Peak resident set size of this process, on Windows or POSIX."""
    if sys.platform == "win32":
        import ctypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        try:
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            kernel.GetCurrentProcess.argtypes = []
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(MemoryCounters),
                ctypes.c_ulong,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            if not psapi.GetProcessMemoryInfo(
                kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            ):
                return 0
        except OSError:
            return 0
        return int(counters.PeakWorkingSetSize)

    import resource

    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if sys.platform == "darwin" else peak * 1024  # KB on Linux


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def measure_latency(predict: Predictor, prompts: list[str], clock: Clock) -> tuple[list[str], list[float]]:
    """Run each prompt once, returning predictions and latencies in milliseconds."""
    predictions: list[str] = []
    latencies: list[float] = []
    for prompt in prompts:
        start = clock()
        predictions.append(predict(prompt))
        latencies.append(max(0.0, (clock() - start) * 1000))
    return predictions, latencies


def _tokens_per_second(predictions: list[str], latencies_ms: list[float]) -> float:
    seconds = sum(latencies_ms) / 1000
    if seconds <= 0:
        return 0.0
    # Word count is an explicit, tokenizer-free proxy; see README.
    tokens = sum(max(1, len(text.split())) for text in predictions)
    return tokens / seconds


@dataclass
class TierResult:
    tier: str
    description: str
    artifact_bytes: int
    artifact_human: str
    peak_rss_bytes: int
    peak_rss_human: str
    test_rows: int
    p95_latency_ms: float
    tokens_per_second: float
    tps_drop_pct: float | None
    verifier_pass_rate: float
    exact_match_rate: float
    gates: dict[str, bool]
    passed: bool

    def to_dict(self) -> dict:
        data = asdict(self)
        data["passed"] = all(self.gates.values())
        return data


def benchmark_tier(
    name: str,
    tier: HardwareTier,
    config: TaskConfig,
    rows: list[dict],
    predict: Predictor,
    artifact_bytes: int,
    peak_rss_bytes: int,
    baseline_predictor: Predictor | None = None,
    clock: Clock = time.perf_counter,
) -> TierResult:
    """Score one tier against all configured envelopes and thresholds."""
    verifier = RowValidator(config, dedupe=False)
    predictions, latencies = measure_latency(
        predict, [row["prompt"] for row in rows], clock
    )
    passed_verifier = 0
    exact = 0
    for row, prediction in zip(rows, predictions):
        if verifier.validate({**row, "response": prediction}) is None:
            passed_verifier += 1
        if em.normalize_command(prediction) == em.normalize_command(row["response"]):
            exact += 1

    total = len(rows)
    p95 = percentile(latencies, 0.95)
    tps = _tokens_per_second(predictions, latencies)
    drop_pct: float | None = None
    if baseline_predictor is not None:
        _, baseline_latencies = measure_latency(
            baseline_predictor, [row["prompt"] for row in rows], clock
        )
        baseline_tps = _tokens_per_second(predictions, baseline_latencies)
        if baseline_tps > 0:
            drop_pct = (baseline_tps - tps) / baseline_tps * 100

    thresholds = tier.benchmark_thresholds
    envelope = tier.memory_envelope
    verifier_rate = passed_verifier / total
    exact_rate = exact / total
    gates = {
        "artifact_within_storage": artifact_bytes <= envelope.storage_gb * 1024**3,
        "peak_rss_within_ram": peak_rss_bytes <= envelope.ram_gb * 1024**3,
        "task_accuracy": exact_rate >= thresholds.min_task_accuracy,
        "validation_pass_rate": verifier_rate >= thresholds.min_validation_pass_rate,
        "p95_latency": p95 <= thresholds.max_p95_latency_ms,
        "tps_drop": drop_pct is None or drop_pct <= thresholds.max_tokens_per_second_drop_pct,
    }
    return TierResult(
        tier=name,
        description=tier.description,
        artifact_bytes=artifact_bytes,
        artifact_human=human_size(artifact_bytes),
        peak_rss_bytes=peak_rss_bytes,
        peak_rss_human=human_size(peak_rss_bytes),
        test_rows=total,
        p95_latency_ms=p95,
        tokens_per_second=tps,
        tps_drop_pct=drop_pct,
        verifier_pass_rate=verifier_rate,
        exact_match_rate=exact_rate,
        gates=gates,
        passed=all(gates.values()),
    )


def render_markdown(results: list[TierResult], model_path: Path) -> str:
    lines = [
        "# Weightless hardware tier benchmark",
        "",
        f"- Artifact: `{model_path}`",
        f"- Test rows: {results[0].test_rows if results else 0}",
        "- Throughput uses a word-count token proxy (no tokenizer dependency).",
        "",
        "| Tier | Artifact | Peak RSS | p95 (ms) | tok/s | Verifier pass | Exact | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for result in results:
        lines.append(
            f"| {result.tier} | {result.artifact_human} | {result.peak_rss_human} | "
            f"{result.p95_latency_ms:.2f} | {result.tokens_per_second:.1f} | "
            f"{result.verifier_pass_rate:.1%} | {result.exact_match_rate:.1%} | "
            f"{'PASS' if result.passed else 'FAIL'} |"
        )
    failed = [
        f"- `{result.tier}`: {', '.join(sorted(k for k, ok in result.gates.items() if not ok))}"
        for result in results
        if not result.passed
    ]
    if failed:
        lines.extend(["", "## Failed gates", *failed])
    lines.append("")
    return "\n".join(lines)


def write_reports(results: list[TierResult], model_path: Path, json_path: Path, md_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_path": str(model_path),
        "all_tiers_pass": all(result.passed for result in results),
        "tiers": [result.to_dict() for result in results],
    }
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(results, model_path), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark a student across hardware tiers.")
    parser.add_argument("--model-path", required=True, type=Path, help="exported artifact path")
    parser.add_argument("--test-data", required=True, type=Path, help="held-out JSONL")
    parser.add_argument("--task-config", type=Path, default=DEFAULT_TASK_CONFIG_PATH)
    parser.add_argument("--targets-config", type=Path, default=DEFAULT_TARGETS_CONFIG_PATH)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="local inference endpoint")
    parser.add_argument("--baseline-model", help="optional baseline for tokens/sec drop gate")
    parser.add_argument("--out-md", type=Path, default=Path("reports/benchmark.md"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/benchmark.json"))
    parser.add_argument("--mock", action="store_true", help="offline stub predictor")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.model_path.exists():
        parser.error(f"model artifact not found: {args.model_path}")
    if not args.test_data.is_file():
        parser.error(f"test data not found: {args.test_data}")

    task_config = load_task_config(args.task_config)
    targets = load_targets_config(args.targets_config)
    rows, rejected = filter_rows(
        [
            json.loads(line)
            for line in args.test_data.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ],
        RowValidator(task_config, dedupe=False),
    )
    for row in rejected:
        print(f"warning: skipped test row: {row.get('reject_reason')}", file=sys.stderr)
    if not rows:
        print("error: no valid test rows", file=sys.stderr)
        return 1

    if args.mock:
        _, predict = em.make_mock_predictors()
        baseline = em.make_mock_predictors()[0] if args.baseline_model else None
    else:
        predict = em.make_http_predictor(str(args.model_path), args.endpoint)
        baseline = (
            em.make_http_predictor(args.baseline_model, args.endpoint)
            if args.baseline_model
            else None
        )

    artifact_bytes = artifact_size(args.model_path)
    predictions, _ = measure_latency(predict, [row["prompt"] for row in rows], time.perf_counter)
    del predictions  # inference before sampling so the peak RSS includes model load
    peak_rss = current_peak_rss_bytes()

    results = [
        benchmark_tier(
            name,
            tier,
            task_config,
            rows,
            predict,
            artifact_bytes,
            peak_rss,
            baseline_predictor=baseline,
        )
        for name, tier in targets.tiers.items()
    ]
    write_reports(results, args.model_path, args.out_json, args.out_md)
    print(render_markdown(results, args.model_path))
    print(f"reports: {args.out_json}, {args.out_md}")
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
