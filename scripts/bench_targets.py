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
import os
import re
import sys
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import eval_model as em
from scripts.export_quant import artifact_size, human_size

try:
    from scripts.generate_data import TASK_TOKEN_BUDGETS
except (ImportError, ModuleNotFoundError):  # pragma: no cover - defensive fallback
    TASK_TOKEN_BUDGETS = {"shell": 96, "json": 128, "regex": 160}
from scripts.filter_data import RowValidator, filter_rows
from weightless.guardrails import strip_reasoning
from weightless.perf import current_peak_rss_bytes, current_vram_bytes, percentile
from weightless.task_schema import (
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


@dataclass
class SystemInfo:
    """A snapshot of the machine a benchmark ran on."""

    cpu_logical_cores: int | None
    available_ram_bytes: int | None
    available_ram_human: str | None
    gpu_vram_bytes: int | None
    gpu_vram_human: str | None
    runtime_backend: str

    def to_dict(self) -> dict:
        return asdict(self)


def available_ram_bytes() -> int | None:
    """Best-effort available system memory: psutil, then Windows, then POSIX."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except ImportError:
        pass

    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        try:
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
        except OSError:
            return None
        return int(status.ullAvailPhys)

    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None
    if pages <= 0 or page_size <= 0:
        return None
    return int(pages) * int(page_size)


def detect_runtime_backend() -> str:
    """Best-effort inference backend: torch accelerator, llama.cpp, or none."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        try:
            import torch_directml

            if not hasattr(torch_directml, "is_available") or torch_directml.is_available():
                return "directml"
        except ImportError:
            pass
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
    except ImportError:
        pass
    try:
        import llama_cpp  # noqa: F401

        return "llama_cpp"
    except ImportError:
        return "none"


# Local endpoints answer with small JSON; anything past this is a malfunction.
MAX_RESPONSE_BYTES = 32 * 1024 * 1024


def _read_capped(response) -> bytes:
    """Read a response body, refusing anything beyond MAX_RESPONSE_BYTES."""
    body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise OSError(f"response exceeds MAX_RESPONSE_BYTES ({MAX_RESPONSE_BYTES})")
    return body


def ollama_model_size(model: str, endpoint: str) -> int | None:
    """Bytes of a served Ollama model, read from its tags listing."""
    base = endpoint.rstrip("/").split("/v1", 1)[0].rstrip("/")
    base = base.removesuffix("/api")
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=5) as response:
            payload = json.loads(_read_capped(response).decode("utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    for item in payload.get("models") or []:
        name = str(item.get("name") or "")
        if name == model or name.split(":")[0] == model:
            size = item.get("size")
            if isinstance(size, int):
                return size
    return None


def detect_system_info(
    *,
    cpu_count: int | None = None,
    ram_bytes: int | None = None,
    backend: str | None = None,
    vram_bytes: int | None = None,
) -> SystemInfo:
    """Summarize the machine. Every probe can be overridden for tests."""
    cores = cpu_count if cpu_count is not None else os.cpu_count()
    memory = ram_bytes if ram_bytes is not None else available_ram_bytes()
    vram = vram_bytes if vram_bytes is not None else current_vram_bytes()
    return SystemInfo(
        cpu_logical_cores=cores,
        available_ram_bytes=memory,
        available_ram_human=human_size(memory) if memory else None,
        gpu_vram_bytes=vram,
        gpu_vram_human=human_size(vram) if vram else None,
        runtime_backend=backend if backend is not None else detect_runtime_backend(),
    )


def measure_latency(predict: Predictor, prompts: list[str], clock: Clock) -> tuple[list[str], list[float]]:
    """Run each prompt once, returning predictions and latencies in milliseconds.

    A failing predictor scores as an empty output instead of aborting the run,
    matching how eval_model treats a broken candidate.
    """
    predictions: list[str] = []
    latencies: list[float] = []
    for prompt in prompts:
        start = clock()
        try:
            output = predict(prompt)
        except Exception as exc:  # noqa: BLE001 - one bad call must not kill the benchmark
            print(f"warning: predictor failed: {exc}", file=sys.stderr)
            output = ""
        latencies.append(max(0.0, (clock() - start) * 1000))
        predictions.append(output)
    return predictions, latencies


def measure_cold_and_warm(
    predict: Predictor, prompts: list[str], clock: Clock
) -> tuple[float, list[str], list[float]]:
    """Time the first call (cold, includes model load), then the warm calls.

    Returns (cold_latency_ms, predictions, warm_latencies_ms). The first prompt
    is run twice: once for the cold timing and once as part of the warm loop.
    """
    if not prompts:
        return 0.0, [], []
    start = clock()
    predict(prompts[0])
    cold_ms = max(0.0, (clock() - start) * 1000)
    predictions, latencies = measure_latency(predict, prompts, clock)
    return cold_ms, predictions, latencies


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0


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
    format_valid_rate: float
    safety_compliance_rate: float
    gates: dict[str, bool]
    passed: bool
    cold_latency_ms: float | None = None
    mean_latency_ms: float = 0.0
    budgets: dict = field(default_factory=dict)
    task_type: str = ""

    def to_dict(self) -> dict:
        data = asdict(self)
        data["passed"] = all(self.gates.values())
        measured = self.peak_rss_bytes > 0
        data["peak_rss_measured"] = measured
        if not measured:
            # No RSS was measured: never show a human size for it.
            data["peak_rss_human"] = None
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
    measurements: tuple[list[str], list[float]] | None = None,
    cold_latency_ms: float | None = None,
) -> TierResult:
    """Score one tier against all configured envelopes and thresholds.

    measurements lets a caller reuse one cold/warm run across every tier;
    without it the predictor is timed here.
    """
    verifier = RowValidator(config, dedupe=False)
    if measurements is None:
        predictions, latencies = measure_latency(
            predict, [row["prompt"] for row in rows], clock
        )
    else:
        predictions, latencies = measurements
    passed_verifier = 0
    exact = 0
    format_valid = 0
    safety = 0
    for row, prediction in zip(rows, predictions):
        # Serving and evaluation strip reasoning first; the tier score must too.
        prediction = strip_reasoning(prediction)
        # Single-line tasks: take the first non-empty line (runner.clean_command).
        if config.task_type != "json":
            for _line in prediction.splitlines():
                if _line.strip():
                    prediction = _line.strip()
                    break
        format_valid += em.format_valid_text(prediction, config.validation)
        safety += em.safety_compliant_text(prediction, config.validation)
        if verifier.validate({**row, "response": prediction}) is None:
            passed_verifier += 1
        if em.normalize_command(prediction) == em.normalize_command(row["response"]):
            exact += 1

    total = len(rows)
    p95 = percentile(latencies, 0.95)
    tps = _tokens_per_second(predictions, latencies)
    drop_pct: float | None = None
    if baseline_predictor is not None:
        baseline_predictions, baseline_latencies = measure_latency(
            baseline_predictor, [row["prompt"] for row in rows], clock
        )
        baseline_tps = _tokens_per_second(baseline_predictions, baseline_latencies)
        if baseline_tps > 0:
            drop_pct = (baseline_tps - tps) / baseline_tps * 100

    thresholds = tier.benchmark_thresholds
    envelope = tier.memory_envelope
    verifier_rate = _rate(passed_verifier, total)
    exact_rate = _rate(exact, total)
    format_rate = _rate(format_valid, total)
    safety_rate = _rate(safety, total)
    gates = {
        "artifact_within_storage": artifact_bytes <= envelope.storage_gb * 1024**3,
        "peak_rss_within_ram": peak_rss_bytes <= envelope.ram_gb * 1024**3,
        "task_accuracy": verifier_rate >= thresholds.min_task_accuracy,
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
        format_valid_rate=format_rate,
        safety_compliance_rate=safety_rate,
        gates=gates,
        passed=all(gates.values()),
        cold_latency_ms=cold_latency_ms,
        mean_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
        budgets={
            "ram_gb": envelope.ram_gb,
            "vram_gb": envelope.vram_gb,
            "storage_gb": envelope.storage_gb,
            "max_p95_latency_ms": thresholds.max_p95_latency_ms,
            "min_task_accuracy": thresholds.min_task_accuracy,
            "min_validation_pass_rate": thresholds.min_validation_pass_rate,
        },
        task_type=config.task_type,
    )


def render_markdown(
    results: list[TierResult], model_path: Path, system: SystemInfo | None = None
) -> str:
    lines = [
        "# Weightless hardware tier benchmark",
        "",
        f"- Artifact: `{model_path}`",
        f"- Test rows: {results[0].test_rows if results else 0}",
        "- Throughput uses a word-count token proxy (no tokenizer dependency).",
    ]
    if system is not None:
        cores = (
            system.cpu_logical_cores
            if system.cpu_logical_cores is not None
            else "unknown"
        )
        lines.extend(
            [
                "",
                "## System",
                "",
                f"- CPU logical cores: {cores}",
                f"- Available RAM: {system.available_ram_human or 'unavailable'}",
                f"- GPU VRAM: {system.gpu_vram_human or 'unavailable'}",
                f"- Runtime backend: {system.runtime_backend}",
            ]
        )
    lines.extend(
        [
            "",
            "| Tier | Artifact | Peak RSS | p95 (ms) | cold (ms) | mean (ms) | tok/s | Verifier pass | Exact | Format | Safety | Status |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for result in results:
        cold = (
            f"{result.cold_latency_ms:.2f}"
            if result.cold_latency_ms is not None
            else "n/a"
        )
        rss = result.peak_rss_human if result.peak_rss_bytes else "n/a"
        lines.append(
            f"| {result.tier} | {result.artifact_human} | {rss} | "
            f"{result.p95_latency_ms:.2f} | {cold} | {result.mean_latency_ms:.2f} | "
            f"{result.tokens_per_second:.1f} | "
            f"{result.verifier_pass_rate:.1%} | {result.exact_match_rate:.1%} | "
            f"{result.format_valid_rate:.1%} | {result.safety_compliance_rate:.1%} | "
            f"{'PASS' if result.passed else 'FAIL'} |"
        )
    if results and results[0].budgets:
        lines.extend(
            [
                "",
                "## Tier budgets",
                "",
                "| Tier | RAM | VRAM | Storage | Accuracy gate | p95 gate |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for result in results:
            budget = result.budgets
            lines.append(
                f"| {result.tier} | {budget['ram_gb']} GB | {budget['vram_gb']} GB | "
                f"{budget['storage_gb']} GB | {budget['min_task_accuracy']} | "
                f"{budget['max_p95_latency_ms']} ms |"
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


REQUIRED_TIER_FIELDS = (
    "tier",
    "artifact_bytes",
    "artifact_human",
    "peak_rss_bytes",
    "peak_rss_human",
    "test_rows",
    "p95_latency_ms",
    "tokens_per_second",
    "verifier_pass_rate",
    "exact_match_rate",
    "format_valid_rate",
    "safety_compliance_rate",
    "gates",
    "passed",
    "budgets",
)
RATE_FIELDS = (
    "verifier_pass_rate",
    "exact_match_rate",
    "format_valid_rate",
    "safety_compliance_rate",
)


def validate_report(payload: object) -> list[str]:
    """Return schema problems in a benchmark report (empty when valid)."""
    if not isinstance(payload, dict):
        return ["report is not an object"]
    problems: list[str] = []
    for name in ("generated_at", "mock", "model_path", "all_tiers_pass", "tiers"):
        if name not in payload:
            problems.append(f"missing field: {name}")
    if not isinstance(payload.get("mock"), bool):
        problems.append("mock must be a boolean")
    tiers = payload.get("tiers")
    if not isinstance(tiers, list):
        return [*problems, "tiers must be a list"]
    for index, tier in enumerate(tiers):
        if not isinstance(tier, dict):
            problems.append(f"tier[{index}] is not an object")
            continue
        for name in REQUIRED_TIER_FIELDS:
            if name not in tier:
                problems.append(f"tier[{index}] missing field: {name}")
        gates = tier.get("gates")
        if not isinstance(gates, dict) or not gates:
            problems.append(f"tier[{index}] gates must be a non-empty object")
        elif tier.get("passed") != all(bool(value) for value in gates.values()):
            problems.append(f"tier[{index}] passed does not match its gates")
        for name in RATE_FIELDS:
            value = tier.get(name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                problems.append(f"tier[{index}] {name} must be a number")
            elif not 0 <= value <= 1:
                problems.append(f"tier[{index}] {name} must be in [0, 1]")
        for name in ("p95_latency_ms", "mean_latency_ms", "tokens_per_second"):
            value = tier.get(name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                problems.append(f"tier[{index}] {name} must be a number")
            elif value < 0:
                problems.append(f"tier[{index}] {name} must be >= 0")
        cold = tier.get("cold_latency_ms")
        if cold is not None and (
            not isinstance(cold, (int, float)) or isinstance(cold, bool) or cold < 0
        ):
            problems.append(
                f"tier[{index}] cold_latency_ms must be a non-negative number"
            )
    if tiers and payload.get("all_tiers_pass") != all(
        tier.get("passed") for tier in tiers if isinstance(tier, dict)
    ):
        problems.append("all_tiers_pass does not match the tiers")
    return problems


def write_reports(
    results: list[TierResult],
    model_path: Path,
    json_path: Path,
    md_path: Path,
    system: SystemInfo | None = None,
    *,
    mock: bool = False,
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated_at": em.utc_timestamp(),
        "mock": mock,
        "model_path": str(model_path),
        "all_tiers_pass": all(result.passed for result in results),
        "system": system.to_dict() if system is not None else None,
        "tiers": [result.to_dict() for result in results],
    }
    problems = validate_report(summary)
    if problems:
        raise ValueError(f"benchmark report failed its own schema: {problems}")
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(results, model_path, system), encoding="utf-8")


@dataclass
class ArtifactComparison:
    """One artifact's side-by-side summary across every hardware tier."""

    name: str
    path: str
    role: str
    size_class: str
    quant: str
    artifact_bytes: int
    artifact_human: str
    gguf_files: list[dict]
    gguf_total_bytes: int
    task_type: str
    peak_rss_bytes: int
    peak_rss_human: str
    p95_latency_ms: float
    mean_latency_ms: float
    tokens_per_second: float
    format_valid_rate: float
    safety_compliance_rate: float
    verifier_pass_rate: float
    exact_match_rate: float
    tiers_passed: int
    tiers_total: int

    def to_dict(self) -> dict:
        data = asdict(self)
        data["peak_rss_measured"] = self.peak_rss_bytes > 0
        return data


def parse_artifact_spec(spec: str) -> tuple[str, Path]:
    """Parse a repeatable NAME=PATH artifact argument."""
    name, separator, path = spec.partition("=")
    if not separator or not name.strip() or not path.strip():
        raise ValueError(f"artifact spec must be NAME=PATH: {spec!r}")
    return name.strip(), Path(path.strip())


def make_mock_artifact_predictor(name: str) -> Predictor:
    """Deterministic offline predictor that varies by artifact name."""
    bad = em.make_mock_predictors()[0]
    good = em.make_mock_predictors()[1]
    lowered = name.casefold()
    if "tiny" in lowered or "q4_k_s" in lowered:
        return bad
    if "q4_k_m" in lowered:
        return lambda prompt: bad(prompt) if sum(map(ord, prompt)) % 5 == 0 else good(prompt)
    return good


def compare_artifacts(
    artifacts: list[tuple[str, Path]],
    tiers: dict[str, HardwareTier],
    config: TaskConfig,
    rows: list[dict],
    predictor_factory: Callable[[str, Path], Predictor],
    rss_fn: Callable[[], int] | None = None,
    clock: Clock = time.perf_counter,
) -> list[ArtifactComparison]:
    """Benchmark each artifact across every tier and summarize it in one row."""
    if not rows:
        raise ValueError("no test rows to benchmark")
    rss_fn = rss_fn or current_peak_rss_bytes
    comparisons: list[ArtifactComparison] = []
    for name, path in artifacts:
        if not path.exists():
            raise FileNotFoundError(f"artifact not found: {path}")
        weight = artifact_size(path)
        predict = predictor_factory(name, path)
        predict(rows[0]["prompt"])  # warm the model so peak RSS includes it
        peak_rss = rss_fn()
        tier_results = [
            benchmark_tier(
                tier_name, tier, config, rows, predict, weight, peak_rss, clock=clock
            )
            for tier_name, tier in tiers.items()
        ]
        first = tier_results[0]
        size_class, quant = em.infer_model_traits(name)
        inventory = em.gguf_inventory(path)
        comparisons.append(
            ArtifactComparison(
                name=name,
                path=str(path),
                role=em.infer_candidate_role(name),
                size_class=size_class,
                quant=quant,
                artifact_bytes=weight,
                artifact_human=human_size(weight),
                gguf_files=inventory,
                gguf_total_bytes=sum(item["bytes"] for item in inventory),
                task_type=config.task_type,
                peak_rss_bytes=peak_rss,
                peak_rss_human=human_size(peak_rss),
                p95_latency_ms=max(result.p95_latency_ms for result in tier_results),
                mean_latency_ms=(
                    sum(result.mean_latency_ms for result in tier_results)
                    / len(tier_results)
                ),
                tokens_per_second=min(result.tokens_per_second for result in tier_results),
                format_valid_rate=first.format_valid_rate,
                safety_compliance_rate=first.safety_compliance_rate,
                verifier_pass_rate=first.verifier_pass_rate,
                exact_match_rate=first.exact_match_rate,
                tiers_passed=sum(1 for result in tier_results if result.passed),
                tiers_total=len(tier_results),
            )
        )
    return comparisons


ARTIFACT_DELTA_FIELDS = (
    "artifact_bytes",
    "gguf_total_bytes",
    "p95_latency_ms",
    "mean_latency_ms",
    "tokens_per_second",
    "verifier_pass_rate",
    "exact_match_rate",
    "format_valid_rate",
    "safety_compliance_rate",
    "tiers_passed",
)


def compute_artifact_deltas(comparisons: list[ArtifactComparison]) -> dict:
    """Difference each artifact against the baseline (or the first one)."""
    if not comparisons:
        return {}
    reference = next(
        (item for item in comparisons if item.role == "baseline"), comparisons[0]
    )
    deltas = {}
    for item in comparisons:
        if item.name == reference.name:
            continue
        deltas[item.name] = {
            field: round(getattr(item, field) - getattr(reference, field), 6)
            for field in ARTIFACT_DELTA_FIELDS
        }
    return {"reference": reference.name, "artifacts": deltas}


def render_comparison_markdown(
    comparisons: list[ArtifactComparison],
    tier_count: int,
    row_count: int,
    system: SystemInfo | None = None,
) -> str:
    lines = [
        "# Weightless artifact comparison",
        "",
        f"- Tiers: {tier_count} from `configs/targets.yaml`",
        f"- Test rows: {row_count}",
        "- Throughput uses a word-count token proxy (no tokenizer dependency).",
    ]
    if system is not None:
        cores = (
            system.cpu_logical_cores
            if system.cpu_logical_cores is not None
            else "unknown"
        )
        lines.extend(
            [
                (
                    f"- System: {cores} logical cores, "
                    f"{system.available_ram_human or 'unknown RAM'}, "
                    f"VRAM {system.gpu_vram_human or 'unavailable'}, "
                    f"backend {system.runtime_backend}"
                ),
            ]
        )
    lines.extend(
        [
            "",
            "| Artifact | Size class | Quant | Artifact | Peak RSS | p95 (ms) | tok/s | Verifier | Exact | Tiers passed | Format | Safety | mean (ms) | GGUF |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in comparisons:
        rss = item.peak_rss_human if item.peak_rss_bytes else "n/a"
        gguf = human_size(item.gguf_total_bytes) if item.gguf_total_bytes else "n/a"
        lines.append(
            f"| {item.name} ({item.role}) | {item.size_class} | {item.quant} | "
            f"{item.artifact_human} | {rss} | {item.p95_latency_ms:.2f} | "
            f"{item.tokens_per_second:.1f} | {item.verifier_pass_rate:.1%} | "
            f"{item.exact_match_rate:.1%} | {item.tiers_passed}/{item.tiers_total} | "
            f"{item.format_valid_rate:.1%} | {item.safety_compliance_rate:.1%} | "
            f"{item.mean_latency_ms:.2f} | {gguf} |"
        )

    deltas = compute_artifact_deltas(comparisons)
    if deltas:
        lines.extend(
            [
                "",
                f"### Deltas vs `{deltas['reference']}`",
                "",
                "| Artifact | Artifact (MiB) | GGUF (MiB) | p95 (ms) | tok/s | Verifier (pp) | Exact (pp) | Format (pp) | Safety (pp) | Tiers |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, values in deltas["artifacts"].items():
            lines.append(
                f"| {name} | {values['artifact_bytes'] / 1024**2:+.1f} | "
                f"{values['gguf_total_bytes'] / 1024**2:+.1f} | "
                f"{values['p95_latency_ms']:+.2f} | "
                f"{values['tokens_per_second']:+.1f} | "
                f"{values['verifier_pass_rate'] * 100:+.1f} | "
                f"{values['exact_match_rate'] * 100:+.1f} | "
                f"{values['format_valid_rate'] * 100:+.1f} | "
                f"{values['safety_compliance_rate'] * 100:+.1f} | "
                f"{values['tiers_passed']:+d} |"
            )
    lines.append("")
    return "\n".join(lines)


def write_comparison_reports(
    comparisons: list[ArtifactComparison],
    tier_count: int,
    row_count: int,
    json_path: Path,
    md_path: Path,
    system: SystemInfo | None = None,
    *,
    mock: bool = False,
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated_at": em.utc_timestamp(),
        "mock": mock,
        "all_artifacts_pass": all(
            item.tiers_passed == item.tiers_total for item in comparisons
        ),
        "system": system.to_dict() if system is not None else None,
        "deltas": compute_artifact_deltas(comparisons),
        "artifacts": [item.to_dict() for item in comparisons],
    }
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(
        render_comparison_markdown(comparisons, tier_count, row_count, system),
        encoding="utf-8",
    )


def load_test_rows(path: Path, config: TaskConfig) -> list[dict]:
    parsed, invalid = em.read_jsonl_rows(path)
    rows, rejected = filter_rows(parsed, RowValidator(config, dedupe=False))
    for row in invalid + rejected:
        print(f"warning: skipped test row: {row.get('reject_reason')}", file=sys.stderr)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark a student across hardware tiers.")
    parser.add_argument("--model-path", type=Path, help="exported artifact path (single mode)")
    parser.add_argument(
        "--artifact",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="artifact for side-by-side comparison, repeatable (enables comparison mode)",
    )
    parser.add_argument(
        "--variants-manifest",
        type=Path,
        help="export variants.json to expand into artifact comparisons",
    )
    parser.add_argument("--test-data", required=True, type=Path, help="held-out JSONL")
    parser.add_argument("--task-config", type=Path, default=DEFAULT_TASK_CONFIG_PATH)
    parser.add_argument("--targets-config", type=Path, default=DEFAULT_TARGETS_CONFIG_PATH)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="local inference endpoint")
    parser.add_argument("--baseline-model", help="optional baseline for tokens/sec drop gate")
    parser.add_argument(
        "--baseline",
        "--baselines",
        dest="baseline",
        action="append",
        default=[],
        metavar="NAME=MODEL",
        help="served baseline to benchmark on the same rows, repeatable",
    )
    parser.add_argument(
        "--target-group",
        help="only benchmark tiers whose name starts with this prefix",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=2048,
        help="context window for served baselines (default: 2048)",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=em.DEFAULT_REPORT_DIR,
        help="where timestamped reports go when --out-json/--out-md are omitted",
    )
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--mock", action="store_true", help="offline stub predictor")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved plan without running predictors or writing reports",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.model_path is not None and not args.model_path.exists():
        parser.error(f"model artifact not found: {args.model_path}")
    if not args.test_data.is_file():
        parser.error(f"test data not found: {args.test_data}")

    task_config = load_task_config(args.task_config)
    targets = load_targets_config(args.targets_config)
    tiers = targets.tiers
    if args.target_group:
        tiers = {
            name: tier
            for name, tier in tiers.items()
            if name.startswith(args.target_group)
        }
        if not tiers:
            parser.error(f"no tiers match --target-group {args.target_group!r}")
    rows = load_test_rows(args.test_data, task_config)
    if not rows:
        print("error: no valid test rows", file=sys.stderr)
        return 1

    artifact_specs = list(args.artifact)
    if args.variants_manifest is not None:
        try:
            artifact_specs.extend(
                f"{name}={path}"
                for name, path in em.load_variant_specs(args.variants_manifest)
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
    if artifact_specs:
        artifacts: list[tuple[str, Path]] = []
        for spec in artifact_specs:
            try:
                artifacts.append(parse_artifact_spec(spec))
            except ValueError as exc:
                parser.error(str(exc))
        if args.dry_run:
            print("[dry-run] no benchmark run, no reports written")
            for name, path in artifacts:
                print(
                    f"artifact: {name} role={em.infer_candidate_role(name)} -> {path}"
                )
            print(f"tiers: {', '.join(tiers)}")
            return 0
        for name, path in artifacts:
            if not path.exists():
                parser.error(f"artifact not found: {path}")
        if args.mock:
            predictor_factory = lambda name, path: make_mock_artifact_predictor(name)
        else:
            _task_budget = TASK_TOKEN_BUDGETS.get(task_config.task_type, 128)
            predictor_factory = lambda name, path: em.make_http_predictor(
                str(path), args.endpoint, max_tokens=_task_budget, stop=["\n"], think=False
            )
        comparisons = compare_artifacts(
            artifacts, tiers, task_config, rows, predictor_factory
        )
        system = detect_system_info()
        json_path, md_path = em.resolve_report_paths(args, "artifact-comparison")
        write_comparison_reports(
            comparisons,
            len(tiers),
            len(rows),
            json_path,
            md_path,
            system=system,
            mock=args.mock,
        )
        print(
            render_comparison_markdown(
                comparisons, len(tiers), len(rows), system
            )
        )
        print(f"reports: {json_path}, {md_path}")
        return (
            0
            if all(item.tiers_passed == item.tiers_total for item in comparisons)
            else 1
        )

    if args.baseline:
        specs: list[tuple[str, str]] = []
        for spec in args.baseline:
            name, separator, model = spec.partition("=")
            if not separator:
                name = model = spec
            if not name.strip() or not model.strip():
                parser.error(f"invalid baseline spec (expected NAME=MODEL): {spec!r}")
            specs.append((name.strip(), model.strip()))
        if args.dry_run:
            print("[dry-run] no benchmark run, no reports written")
            for name, model in specs:
                print(f"baseline: {name} -> {model}")
            print(f"tiers: {', '.join(tiers)}")
            return 0
        system = detect_system_info()
        for name, model in specs:
            predict = (
                em.make_mock_predictors()[1]
                if args.mock
                else em.make_http_predictor(
                    model, args.endpoint, num_ctx=args.num_ctx,
                    max_tokens=TASK_TOKEN_BUDGETS.get(task_config.task_type, 128),
                    stop=["\n"], think=False
                )
            )
            artifact_bytes = (
                0
                if args.mock
                else (ollama_model_size(model, args.endpoint) or 0)
            )
            cold_ms, predictions, latencies = measure_cold_and_warm(
                predict, [row["prompt"] for row in rows], time.perf_counter
            )
            peak_rss = current_peak_rss_bytes()
            results = [
                benchmark_tier(
                    tier_name,
                    tier,
                    task_config,
                    rows,
                    predict,
                    artifact_bytes,
                    peak_rss,
                    measurements=(predictions, latencies),
                    cold_latency_ms=cold_ms,
                )
                for tier_name, tier in tiers.items()
            ]
            slug = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-") or "baseline"
            json_path, md_path = em.timestamped_report_paths(
                args.report_dir, f"benchmark-{slug}"
            )
            write_reports(
                results, Path(model), json_path, md_path, system=system, mock=args.mock
            )
            print(f"baseline {name}: {json_path}, {md_path}")
        return 0

    if args.model_path is None:
        parser.error(
            "--model-path is required unless --artifact or --baseline is given"
        )

    json_path, md_path = em.resolve_report_paths(args, "benchmark")

    if args.dry_run:
        print("[dry-run] no benchmark run, no reports written")
        print(f"model: {args.model_path}")
        print(f"tiers: {', '.join(tiers)}")
        return 0

    if args.mock:
        _, predict = em.make_mock_predictors()
        baseline = em.make_mock_predictors()[0] if args.baseline_model else None
    else:
        _task_budget = TASK_TOKEN_BUDGETS.get(task_config.task_type, 128)
        predict = em.make_http_predictor(
            str(args.model_path), args.endpoint, num_ctx=args.num_ctx,
            max_tokens=_task_budget, stop=["\n"], think=False
        )
        baseline = (
            em.make_http_predictor(
                args.baseline_model, args.endpoint, num_ctx=args.num_ctx,
                max_tokens=_task_budget, stop=["\n"], think=False
            )
            if args.baseline_model
            else None
        )

    system = detect_system_info()
    artifact_bytes = artifact_size(args.model_path)
    cold_ms, predictions, latencies = measure_cold_and_warm(
        predict, [row["prompt"] for row in rows], time.perf_counter
    )
    # Sample after the cold call so peak RSS includes the loaded model.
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
            measurements=(predictions, latencies),
            cold_latency_ms=cold_ms,
        )
        for name, tier in tiers.items()
    ]
    write_reports(
        results, args.model_path, json_path, md_path, system=system, mock=args.mock
    )
    print(render_markdown(results, args.model_path, system))
    print(f"reports: {json_path}, {md_path}")
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
