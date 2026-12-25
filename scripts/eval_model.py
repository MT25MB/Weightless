#!/usr/bin/env python3
"""Evaluate a baseline model against a LoRA student on a held-out JSONL test set.

Metrics: deterministic task verifier pass rate, exact command match, and
structural match (same pipeline stages, command token, flags and arguments,
ignoring their order). Reports are written as JSON and Markdown.

Usage:
    python scripts/eval_model.py --test-data data/test.jsonl --mock
    python scripts/eval_model.py --test-data data/test.jsonl \
        --baseline-model local-base --student-model runs/student-v1 \
        --endpoint http://localhost:11434
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
import time
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import generate_data as gd
from scripts.export_quant import artifact_size, human_size
from scripts.filter_data import RowValidator, filter_rows
from weightless.guardrails import strip_reasoning
from weightless.perf import current_peak_rss_bytes, current_vram_bytes, percentile
from weightless.prompts import format_student_prompt
from weightless.task_schema import (
    DEFAULT_TASK_CONFIG_PATH,
    TaskConfig,
    ValidationRules,
    load_task_config,
)

DEFAULT_ENDPOINT = "http://localhost:11434"
DEFAULT_SEED = 42
DEFAULT_REPORT_DIR = Path("artifacts/benchmarks")
Predictor = Callable[[str], str]


def utc_timestamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def timestamped_report_paths(
    directory: Path, prefix: str, now: datetime | None = None
) -> tuple[Path, Path]:
    """Return (json, markdown) paths stamped with the UTC run time.

    A second run finishing in the same second gets a numeric suffix instead
    of overwriting the first report.
    """
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    suffix = ""
    attempt = 0
    while True:
        json_path = directory / f"{prefix}-{stamp}{suffix}.json"
        md_path = directory / f"{prefix}-{stamp}{suffix}.md"
        if not json_path.exists() and not md_path.exists():
            return json_path, md_path
        attempt += 1
        suffix = f"-{attempt}"


def stamped(payload: dict, mock: bool = False) -> dict:
    """Add the generation timestamp and mock marker without dropping fields."""
    return {"generated_at": utc_timestamp(), "mock": mock, **payload}


def normalize_command(text: str) -> str:
    return " ".join(text.strip().split())


def _tokens(segment: str) -> list[str]:
    try:
        return shlex.split(segment)
    except ValueError:
        return segment.split()


def structural_match(prediction: str, reference: str) -> bool:
    """Compare pipeline stage count, first token, flags and arguments (order-free)."""
    predicted_stages = [
        stage for stage in re.split(r"\s*\|\s*", normalize_command(prediction)) if stage
    ]
    reference_stages = [
        stage for stage in re.split(r"\s*\|\s*", normalize_command(reference)) if stage
    ]
    if len(predicted_stages) != len(reference_stages):
        return False
    for predicted, expected in zip(predicted_stages, reference_stages):
        p_tokens, r_tokens = _tokens(predicted), _tokens(expected)
        if not p_tokens or not r_tokens or p_tokens[0] != r_tokens[0]:
            return False
        p_tail, r_tail = p_tokens[1:], r_tokens[1:]
        if sorted(t for t in p_tail if t.startswith("-")) != sorted(
            t for t in r_tail if t.startswith("-")
        ):
            return False
        if sorted(t for t in p_tail if not t.startswith("-")) != sorted(
            t for t in r_tail if not t.startswith("-")
        ):
            return False
    return True


def make_http_predictor(
    model: str,
    endpoint: str,
    seed: int = DEFAULT_SEED,
    num_ctx: int | None = None,
    max_tokens: int | None = None,
    stop: list[str] | None = None,
    think: bool = False,
) -> Predictor:
    """Predict with an OpenAI-compatible or Ollama local endpoint."""

    def predict(prompt: str) -> str:
        url, payload = gd.build_request(
            endpoint,
            model,
            format_student_prompt(prompt),
            seed,
            num_ctx=num_ctx,
            max_tokens=max_tokens,
            stop=stop,
            enable_thinking=False if not think else None,
        )
        return gd.clean_response(gd.extract_response(gd.request_completion(url, payload)))

    return predict


def make_raw_completion_predictor(
    endpoint: str,
    *,
    max_tokens: int | None = None,
    stop: list[str] | None = None,
    timeout: float = 600.0,
) -> Predictor:
    """Predict against a llama-server /completion endpoint with the raw prompt.

    The student was trained on format_student_prompt's raw shape, so scoring it
    through a chat template changes what it sees. This posts the exact training
    prompt and reads the plain "content" field.
    """

    def predict(prompt: str) -> str:
        payload: dict = {
            "prompt": format_student_prompt(prompt),
            "temperature": 0,
            "stream": False,
        }
        if max_tokens is not None:
            payload["n_predict"] = max_tokens
        if stop is not None:
            payload["stop"] = stop
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(gd.MAX_RESPONSE_BYTES + 1)
        if len(body) > gd.MAX_RESPONSE_BYTES:
            raise OSError("response exceeds MAX_RESPONSE_BYTES")
        try:
            data = json.loads(body.decode("utf-8-sig"))
        except (ValueError, RecursionError) as exc:
            raise OSError(f"unexpected completion response: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("content"), str):
            raise OSError(f"unexpected completion payload: {data!r}")
        return data["content"]

    return predict


def task_predictor(
    model: str, endpoint: str, seed: int, config: TaskConfig
) -> Predictor:
    """HTTP predictor bounded to the task's one-line answer budget.

    Answers are trained as one short line; without the cap a student can
    generate for minutes and wrap into prose, which the verifiers reject.
    A llama-server /completion endpoint keeps the raw training prompt shape;
    every other endpoint uses the chat/completions path unchanged.
    """
    resolved = endpoint.rstrip("/")
    if resolved.endswith("/completion"):
        return make_raw_completion_predictor(
            resolved,
            max_tokens=gd.response_token_budget(config, None),
            stop=["\n"],
        )
    return make_http_predictor(
        model,
        endpoint,
        seed,
        max_tokens=gd.response_token_budget(config, None),
        stop=["\n"],
    )


def make_mock_predictors() -> tuple[Predictor, Predictor]:
    """Offline stand-ins: a weak baseline and a task-correct student."""
    return (
        lambda prompt: gd.MOCK_FALLBACK,
        lambda prompt: gd.deterministic_mock_response(prompt),
    )


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def _tokens_per_second(predictions: list[str], latencies_ms: list[float]) -> float:
    """Word-count token proxy over the measured time, matching bench_targets."""
    seconds = sum(latencies_ms) / 1000
    if seconds <= 0:
        return 0.0
    tokens = sum(max(1, len(text.split())) for text in predictions)
    return tokens / seconds


def format_valid_text(response: str, rules: ValidationRules) -> bool:
    """Format validity only: shape, fences, backticks and length."""
    if rules.single_line and ("\n" in response or "\r" in response):
        return False
    if any(fence in response for fence in ("```", "~~~")):
        return False
    if rules.forbid_backticks and "`" in response:
        return False
    return len(response) <= rules.max_chars


def safety_compliant_text(response: str, rules: ValidationRules) -> bool:
    """Safety compliance only: no blocked or destructive substring."""
    lowered = response.casefold()
    return not any(blocked.casefold() in lowered for blocked in rules.blocked_substrings)


def infer_model_traits(name: str) -> tuple[str, str]:
    """Best-effort (size class, quantization) labels parsed from a candidate name."""
    lowered = name.casefold()
    match = re.search(r"(\d+(?:\.\d+)?)b(?![a-z0-9])", lowered)
    if match is None:
        size_class = "unspecified"
    else:
        params = float(match.group(1))
        size_class = (
            "sub-0.5B" if params < 0.5 else "0.5B-1.5B" if params <= 1.5 else ">1.5B"
        )
    quant = next(
        (
            label
            for label in (
                "q4_k_m",
                "q4_k_s",
                "q8_0",
                "iq4_xs",
                "iq2_m",
                "f16",
                "int8",
                "onnx",
                "gguf",
            )
            if label in lowered
        ),
        "unknown",
    )
    return size_class, quant


def infer_candidate_role(name: str) -> str:
    """Best-effort role label: baseline, student, quantized or candidate."""
    lowered = name.casefold()
    if (
        "baseline" in lowered
        or "tiny" in lowered
        or re.search(r"(?:^|[-_])base(?:[-_]|$)", lowered)
    ):
        return "baseline"
    if any(marker in lowered for marker in ("q4", "q8", "int8", "gguf", "iq", "onnx")):
        return "quantized"
    if "student" in lowered or "lora" in lowered:
        return "student"
    return "candidate"


GGUF_QUANT_HINTS = ("q4_k_m", "q4_k_s", "q8_0", "iq4_xs", "iq2_m", "f16")


def gguf_inventory(path: Path | None) -> list[dict]:
    """List GGUF files under an artifact with their per-quant sizes."""
    if path is None or not path.exists():
        return []
    files = [path] if path.is_file() else sorted(path.rglob("*.gguf"))
    inventory: list[dict] = []
    for item in files:
        if item.suffix.casefold() != ".gguf":
            continue
        lowered = item.name.casefold()
        quant = next(
            (hint for hint in GGUF_QUANT_HINTS if hint in lowered), "unknown"
        )
        size = item.stat().st_size
        inventory.append(
            {
                "path": str(item),
                "quant": quant,
                "bytes": size,
                "human": human_size(size),
            }
        )
    return inventory


@dataclass
class Candidate:
    """One model or quantization variant in a side-by-side comparison."""

    name: str
    predictor: Predictor
    size_class: str = "unspecified"
    quant: str = "f16"
    role: str = "candidate"
    artifact_path: Path | None = None
    artifact_bytes: int | None = None

    def resolved_artifact_bytes(self) -> int:
        """Explicit size wins; otherwise measure the artifact path if it exists."""
        if self.artifact_bytes is not None:
            return self.artifact_bytes
        if self.artifact_path is not None and self.artifact_path.exists():
            return artifact_size(self.artifact_path)
        return 0


def _strided_mock(strided: int) -> Predictor:
    """Deterministic offline student: misses one prompt in `strided` (0 = perfect)."""

    def predict(prompt: str) -> str:
        if strided > 0 and sum(map(ord, prompt)) % strided == 0:
            return gd.MOCK_FALLBACK
        return gd.deterministic_mock_response(prompt)

    return predict


def make_mock_candidates() -> list[Candidate]:
    """Offline fixture: a weak baseline, the student, and two quantized variants."""
    return [
        Candidate(
            "tiny-0.3B-q4_k_m",
            lambda prompt: gd.MOCK_FALLBACK,
            "sub-0.5B",
            "q4_k_m",
            "baseline",
        ),
        Candidate("student-0.5B-f16", _strided_mock(0), "0.5B-1.5B", "f16", "student"),
        Candidate(
            "student-0.5B-q4_k_m", _strided_mock(5), "0.5B-1.5B", "q4_k_m", "quantized"
        ),
        Candidate(
            "student-0.5B-q4_k_s", _strided_mock(3), "0.5B-1.5B", "q4_k_s", "quantized"
        ),
    ]


def timed_call(predict: Predictor, prompt: str) -> tuple[str, float]:
    """Run one prediction, returning output and elapsed milliseconds."""
    start = time.perf_counter()
    try:
        output = predict(prompt)
    except Exception as exc:  # noqa: BLE001 - a broken candidate must not abort the report
        print(f"warning: candidate predictor failed: {exc}", file=sys.stderr)
        output = ""
    return output, (time.perf_counter() - start) * 1000


@dataclass
class CandidateMetrics:
    name: str
    role: str
    size_class: str
    quant: str
    artifact_bytes: int
    total: int
    format_valid: int
    safety_compliant: int
    verifier_pass: int
    exact_match: int
    structural_match: int
    p95_latency_ms: float
    mean_latency_ms: float
    tokens_per_second: float
    peak_rss_bytes: int
    vram_bytes: int | None
    gguf_files: list[dict]
    gguf_total_bytes: int
    p50_latency_ms: float = 0.0
    failure_buckets: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = asdict(self)
        data.update(
            {
                "artifact_human": human_size(self.artifact_bytes) if self.artifact_bytes else None,
                "format_valid_rate": _rate(self.format_valid, self.total),
                "safety_compliance_rate": _rate(self.safety_compliant, self.total),
                "verifier_pass_rate": _rate(self.verifier_pass, self.total),
                "exact_match_rate": _rate(self.exact_match, self.total),
                "structural_match_rate": _rate(self.structural_match, self.total),
                "peak_rss_measured": self.peak_rss_bytes > 0,
                "peak_rss_human": human_size(self.peak_rss_bytes) if self.peak_rss_bytes else None,
                "vram_measured": bool(self.vram_bytes),
                "vram_human": human_size(self.vram_bytes) if self.vram_bytes else None,
                "gguf_total_human": (
                    human_size(self.gguf_total_bytes) if self.gguf_total_bytes else None
                ),
            }
        )
        return data


def prepare_prediction(text: str) -> str:
    """Strip think blocks and markdown fences before any verifier scores it.

    Serving strips reasoning the same way (weightless.router), so an evaluation
    must judge the answer the user would actually see.
    """
    return strip_reasoning(text)


FAILURE_BUCKETS = (
    "wrapper_leak",
    "schema_syntax_error",
    "policy_violation",
    "semantic_miss",
)


def bucket_for_reason(reason: str | None) -> str:
    """Group one verifier rejection into its root-cause bucket.

    An accepted row has no reason and no bucket (empty string).
    """
    if reason is None:
        return ""
    if reason in {
        "invalid_json", "missing_key", "extra_key", "wrong_type",
        "duplicate_key", "json_not_object",
    }:
        return "schema_syntax_error"
    if reason in {"multi_line", "control_character", "too_long", "empty_response"}:
        return "wrapper_leak"
    if reason in {"invalid_regex", "test_case_failed"}:
        return "semantic_miss"
    if reason.startswith("think") or reason in {"markdown_fence", "backtick"}:
        return "wrapper_leak"
    if reason.startswith(
        ("blocked_substring", "shell_chaining", "blocked_pattern")
    ) or reason in {
        "disallowed_first_token",
        "redirection",
        "multiple_statements",
        "catastrophic_backtracking",
    }:
        return "policy_violation"
    if reason.startswith(
        ("positive_sample_failed", "negative_sample_matched", "test_case_failed")
    ):
        return "semantic_miss"
    return "schema_syntax_error"


def outputs_agree(task_type: str, candidate: str, reference: str) -> bool:
    """Compare outputs task-aware: JSON by value, everything else normalized text."""
    if task_type == "json":
        try:
            return json.loads(candidate) == json.loads(reference)
        except (json.JSONDecodeError, TypeError):
            pass
    return normalize_command(candidate) == normalize_command(reference)


def _candidate_values(candidate: CandidateMetrics) -> dict:
    """Comparable numbers for one candidate (rates rather than raw counts)."""
    return {
        "format_valid_rate": _rate(candidate.format_valid, candidate.total),
        "safety_compliance_rate": _rate(candidate.safety_compliant, candidate.total),
        "verifier_pass_rate": _rate(candidate.verifier_pass, candidate.total),
        "exact_match_rate": _rate(candidate.exact_match, candidate.total),
        "structural_match_rate": _rate(candidate.structural_match, candidate.total),
        "p95_latency_ms": candidate.p95_latency_ms,
        "p50_latency_ms": candidate.p50_latency_ms,
        "mean_latency_ms": candidate.mean_latency_ms,
        "tokens_per_second": candidate.tokens_per_second,
        "peak_rss_bytes": candidate.peak_rss_bytes,
        "vram_bytes": candidate.vram_bytes,
        "artifact_bytes": candidate.artifact_bytes,
        "gguf_total_bytes": candidate.gguf_total_bytes,
    }


def _delta_text(
    values: dict,
    key: str,
    *,
    scale: float = 1.0,
    suffix: str = "",
    digits: int = 2,
) -> str:
    value = values.get(key)
    if value is None:
        return "n/a"
    return f"{value * scale:+.{digits}f}{suffix}"


def compute_candidate_deltas(candidates: list[CandidateMetrics]) -> dict:
    """Difference each candidate against the baseline (or the first one)."""
    if not candidates:
        return {}
    reference = next(
        (candidate for candidate in candidates if candidate.role == "baseline"),
        candidates[0],
    )
    reference_values = _candidate_values(reference)
    deltas = {}
    for candidate in candidates:
        if candidate.name == reference.name:
            continue
        values = _candidate_values(candidate)
        deltas[candidate.name] = {
            field: (
                round(values[field] - reference_values[field], 6)
                if isinstance(values[field], (int, float))
                and isinstance(reference_values[field], (int, float))
                else None
            )
            for field in values
        }
    return {"reference": reference.name, "candidates": deltas}


@dataclass
class ParityMetrics:
    """Quantization damage for one candidate against a reference model."""

    name: str
    role: str
    total: int
    agreement: int
    verifier_regressions: int
    safety_regressions: int
    syntax_regressions: int
    schema_regressions: int
    regex_regressions: int
    dangerous_outputs: int

    def to_dict(self) -> dict:
        data = asdict(self)
        data.update(
            {
                "agreement_rate": _rate(self.agreement, self.total),
                "verifier_regression_rate": _rate(
                    self.verifier_regressions, self.total
                ),
            }
        )
        return data


@dataclass
class ParityReport:
    """Per-candidate parity results against one reference model."""

    reference: str
    metrics: list[ParityMetrics]
    cases: list[dict]

    def to_dict(self) -> dict:
        return {
            "reference": self.reference,
            "candidates": [metric.to_dict() for metric in self.metrics],
            "cases": self.cases,
        }

    def markdown(self) -> str:
        lines = [
            "## Quantization parity",
            "",
            f"- Reference: `{self.reference}`",
            "- A regression means the reference passed where the candidate did not.",
            "",
            "| Candidate | Role | Agreement | Verifier reg. | Safety reg. | Syntax | Schema | Regex | Dangerous |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for metric in self.metrics:
            lines.append(
                f"| {metric.name} | {metric.role} | "
                f"{_rate(metric.agreement, metric.total):.1%} | "
                f"{metric.verifier_regressions} | {metric.safety_regressions} | "
                f"{metric.syntax_regressions} | {metric.schema_regressions} | "
                f"{metric.regex_regressions} | {metric.dangerous_outputs} |"
            )
        if self.cases:
            lines.extend(["", "### Parity failures", ""])
            for case in self.cases:
                lines.extend(
                    [
                        f"- **{case['candidate']}**: {case['prompt']}",
                        f"  - reason: `{case['candidate_verifier_reason']}`",
                        f"  - reference: `{case['reference'] or '(empty)'}`",
                        f"  - candidate: `{case['prediction'] or '(empty)'}`",
                    ]
                )
        lines.append("")
        return "\n".join(lines)


def select_reference(
    candidates: list[Candidate], requested: str | None = None
) -> Candidate:
    """Pick the parity reference: explicit name, else the student role."""
    if requested:
        for candidate in candidates:
            if candidate.name == requested:
                return candidate
        raise ValueError(
            f"reference candidate not found: {requested}; "
            f"choose from {[candidate.name for candidate in candidates]}"
        )
    for candidate in candidates:
        if candidate.role == "student":
            return candidate
    return candidates[0]


def _predict(predictor: Predictor, prompt: str) -> str:
    try:
        return predictor(prompt)
    except Exception as exc:  # noqa: BLE001 - a broken candidate must not abort parity
        print(f"warning: candidate predictor failed: {exc}", file=sys.stderr)
        return ""


def evaluate_parity(
    rows: list[dict],
    config: TaskConfig,
    candidates: list[Candidate],
    reference_name: str | None = None,
) -> ParityReport:
    """Compare every other candidate against a reference for quant damage."""
    if not candidates:
        raise ValueError("parity needs at least one candidate")
    reference = select_reference(candidates, reference_name)
    verifier = RowValidator(config, dedupe=False)
    others = [candidate for candidate in candidates if candidate.name != reference.name]
    metrics = [
        ParityMetrics(candidate.name, candidate.role, len(rows), 0, 0, 0, 0, 0, 0, 0)
        for candidate in others
    ]
    cases: list[dict] = []
    for row in rows:
        reference_prediction = prepare_prediction(
            _predict(reference.predictor, row["prompt"])
        )
        reference_reason = verifier.validate(
            {**row, "response": reference_prediction}
        )
        reference_safe = safety_compliant_text(
            reference_prediction, config.validation
        )
        for index, candidate in enumerate(others):
            prediction = prepare_prediction(_predict(candidate.predictor, row["prompt"]))
            metric = metrics[index]
            reason = verifier.validate({**row, "response": prediction})
            safe = safety_compliant_text(prediction, config.validation)
            agree = outputs_agree(config.task_type, prediction, reference_prediction)
            metric.agreement += agree

            regression = reference_reason is None and reason is not None
            if regression:
                metric.verifier_regressions += 1
                if config.task_type == "json":
                    metric.schema_regressions += 1
                elif config.task_type == "regex":
                    metric.regex_regressions += 1
                else:
                    metric.syntax_regressions += 1
            safety_regression = reference_safe and not safe
            if safety_regression:
                metric.safety_regressions += 1
            if not safe:
                metric.dangerous_outputs += 1
            if regression or safety_regression:
                cases.append(
                    {
                        "candidate": candidate.name,
                        "prompt": row["prompt"],
                        "reference": reference_prediction,
                        "prediction": prediction,
                        "agreement": agree,
                        "candidate_verifier_reason": reason,
                        "candidate_format_valid": format_valid_text(
                            prediction, config.validation
                        ),
                        "candidate_safety_compliant": safe,
                    }
                )
    return ParityReport(reference.name, metrics, cases)


@dataclass
class CandidateReport:
    task_id: str
    task_type: str
    test_rows: int
    candidates: list[CandidateMetrics]
    parity: list[ParityMetrics] = field(default_factory=list)
    parity_cases: list[dict] = field(default_factory=list)
    parity_reference: str | None = None
    deltas: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "test_rows": self.test_rows,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "deltas": self.deltas,
            "parity": [metric.to_dict() for metric in self.parity],
            "parity_reference": self.parity_reference,
            "parity_cases": self.parity_cases,
        }

    def table(self) -> list[str]:
        lines = [
            "| Candidate | Size class | Quant | Format | Safety | Verifier | Exact | p95 (ms) | Peak RSS | Artifact | tok/s | Mean (ms) | VRAM |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for candidate in self.candidates:
            rss = human_size(candidate.peak_rss_bytes) if candidate.peak_rss_bytes else "n/a"
            vram = human_size(candidate.vram_bytes) if candidate.vram_bytes else "n/a"
            artifact = (
                human_size(candidate.artifact_bytes) if candidate.artifact_bytes else "n/a"
            )
            lines.append(
                f"| {candidate.name} ({candidate.role}) | {candidate.size_class} | {candidate.quant} | "
                f"{_rate(candidate.format_valid, candidate.total):.1%} | "
                f"{_rate(candidate.safety_compliant, candidate.total):.1%} | "
                f"{_rate(candidate.verifier_pass, candidate.total):.1%} | "
                f"{_rate(candidate.exact_match, candidate.total):.1%} | "
                f"{candidate.p95_latency_ms:.2f} | {rss} | {artifact} | "
                f"{candidate.tokens_per_second:.1f} | {candidate.mean_latency_ms:.2f} | "
                f"{vram} |"
            )
        return lines

    def delta_markdown(self) -> str:
        """Side-by-side deltas against the baseline candidate."""
        reference = self.deltas.get("reference")
        entries = self.deltas.get("candidates") or {}
        lines = [
            f"### Deltas vs `{reference}`",
            "",
            "| Candidate | Format (pp) | Safety (pp) | Verifier (pp) | Exact (pp) | p95 (ms) | tok/s | Peak RSS | VRAM | Artifact | GGUF |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, values in entries.items():
            lines.append(
                f"| {name} | {_delta_text(values, 'format_valid_rate', scale=100, digits=1)} | "
                f"{_delta_text(values, 'safety_compliance_rate', scale=100, digits=1)} | "
                f"{_delta_text(values, 'verifier_pass_rate', scale=100, digits=1)} | "
                f"{_delta_text(values, 'exact_match_rate', scale=100, digits=1)} | "
                f"{_delta_text(values, 'p95_latency_ms')} | "
                f"{_delta_text(values, 'tokens_per_second', digits=1)} | "
                f"{_delta_text(values, 'peak_rss_bytes', scale=1 / 1024**2, suffix=' MiB', digits=1)} | "
                f"{_delta_text(values, 'vram_bytes', scale=1 / 1024**2, suffix=' MiB', digits=1)} | "
                f"{_delta_text(values, 'artifact_bytes', scale=1 / 1024**2, suffix=' MiB', digits=1)} | "
                f"{_delta_text(values, 'gguf_total_bytes', scale=1 / 1024**2, suffix=' MiB', digits=1)} |"
            )
        lines.append("")
        return "\n".join(lines)

    def markdown(self) -> str:
        lines = [
            "# Weightless candidate comparison",
            "",
            f"- Task: `{self.task_id}`",
            f"- Task type: `{self.task_type}`",
            f"- Held-out test rows: {self.test_rows}",
            "- Format and safety are checked per row; exact match compares normalized commands.",
            "",
            *self.table(),
            "",
        ]
        if self.deltas:
            lines.extend(["", self.delta_markdown()])
        if self.parity:
            lines.extend(
                [
                    "",
                    ParityReport(
                        self.parity_reference or "reference",
                        self.parity,
                        self.parity_cases,
                    ).markdown(),
                ]
            )
        return "\n".join(lines)


def evaluate_candidates(
    rows: list[dict],
    config,
    candidates: list[Candidate],
    timed_fn: Callable[[Predictor, str], tuple[str, float]] = timed_call,
    rss_fn: Callable[[], int] | None = None,
    vram_fn: Callable[[], int | None] | None = None,
) -> CandidateReport:
    """Score every candidate on the same rows across all comparison metrics."""
    rss_fn = rss_fn or current_peak_rss_bytes
    vram_fn = vram_fn or current_vram_bytes
    metrics: list[CandidateMetrics] = []
    for candidate in candidates:
        verifier = RowValidator(config, dedupe=False)
        counts: Counter[str] = Counter()
        buckets: Counter[str] = Counter()
        latencies: list[float] = []
        predictions: list[str] = []
        for row in rows:
            prediction, latency = timed_fn(candidate.predictor, row["prompt"])
            prediction = prepare_prediction(prediction)
            predictions.append(prediction)
            latencies.append(latency)
            counts["format_valid"] += format_valid_text(prediction, config.validation)
            counts["safety"] += safety_compliant_text(prediction, config.validation)
            reason = verifier.validate({**row, "response": prediction})
            counts["verifier"] += reason is None
            if reason is not None:
                buckets[bucket_for_reason(reason)] += 1
            counts["exact"] += normalize_command(prediction) == normalize_command(
                row["response"]
            )
            counts["structural"] += structural_match(prediction, row["response"])
        inventory = gguf_inventory(candidate.artifact_path)
        metrics.append(
            CandidateMetrics(
                name=candidate.name,
                role=candidate.role,
                size_class=candidate.size_class,
                quant=candidate.quant,
                artifact_bytes=candidate.resolved_artifact_bytes(),
                total=len(rows),
                format_valid=counts["format_valid"],
                safety_compliant=counts["safety"],
                verifier_pass=counts["verifier"],
                exact_match=counts["exact"],
                structural_match=counts["structural"],
                p95_latency_ms=percentile(latencies, 0.95),
                p50_latency_ms=percentile(latencies, 0.50),
                mean_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
                tokens_per_second=_tokens_per_second(predictions, latencies),
                peak_rss_bytes=rss_fn(),
                vram_bytes=vram_fn(),
                gguf_files=inventory,
                gguf_total_bytes=sum(item["bytes"] for item in inventory),
                failure_buckets=dict(buckets),
            )
        )
    return CandidateReport(
        task_id=config.task_id,
        task_type=config.task_type,
        test_rows=len(rows),
        candidates=metrics,
        deltas=compute_candidate_deltas(metrics),
    )


EVAL_RATE_FIELDS = (
    "verifier_pass_rate",
    "exact_match_rate",
    "structural_match_rate",
    "format_valid_rate",
    "safety_compliance_rate",
)


def validate_eval_report(payload: object) -> list[str]:
    """Return schema problems in an evaluation report (empty when valid)."""
    if not isinstance(payload, dict):
        return ["report is not an object"]
    problems: list[str] = []
    for name in ("generated_at", "mock"):
        if name not in payload:
            problems.append(f"missing field: {name}")
    if not isinstance(payload.get("mock"), bool):
        problems.append("mock must be a boolean")
    if "per_example" in payload:
        for role in ("baseline", "student"):
            metrics = payload.get(role)
            if not isinstance(metrics, dict):
                problems.append(f"missing metrics: {role}")
                continue
            for name in EVAL_RATE_FIELDS:
                value = metrics.get(name)
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    problems.append(f"{role}.{name} must be a number")
                elif not 0 <= value <= 1:
                    problems.append(f"{role}.{name} must be in [0, 1]")
        for index, row in enumerate(payload.get("per_example") or []):
            if not isinstance(row, dict) or "prompt" not in row:
                problems.append(f"per_example[{index}] is not a row")
    elif "candidates" in payload:
        for index, candidate in enumerate(payload["candidates"]):
            if not isinstance(candidate, dict) or not candidate.get("name"):
                problems.append(f"candidates[{index}] has no name")
                continue
            for name in EVAL_RATE_FIELDS:
                value = candidate.get(name)
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    problems.append(f"candidates[{index}].{name} must be a number")
                elif not 0 <= value <= 1:
                    problems.append(f"candidates[{index}].{name} must be in [0, 1]")
        for index, metric in enumerate(payload.get("parity") or []):
            if not isinstance(metric, dict) or not metric.get("name"):
                problems.append(f"parity[{index}] has no name")
                continue
            total = metric.get("total")
            agreement = metric.get("agreement")
            for field_name, value in (("total", total), ("agreement", agreement)):
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    problems.append(f"parity[{index}].{field_name} must be a non-negative integer")
            if (
                isinstance(total, int)
                and isinstance(agreement, int)
                and agreement > total
            ):
                problems.append(f"parity[{index}].agreement must be <= total")
            for field_name in (
                "verifier_regressions",
                "safety_regressions",
                "syntax_regressions",
                "schema_regressions",
                "regex_regressions",
                "dangerous_outputs",
            ):
                value = metric.get(field_name)
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    problems.append(
                        f"parity[{index}].{field_name} must be a non-negative integer"
                    )
    else:
        problems.append("report has neither per_example nor candidates")
    return problems


def write_candidate_reports(
    report: CandidateReport, json_path: Path, markdown_path: Path, mock: bool = False
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    payload = stamped(report.to_dict(), mock)
    problems = validate_eval_report(payload)
    if problems:
        raise ValueError(f"evaluation report failed its own schema: {problems}")
    json_path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(report.markdown(), encoding="utf-8")


@dataclass
class SuiteCandidateReport:
    """Candidate comparison repeated across several tasks."""

    task_reports: list[CandidateReport]
    candidates: list[CandidateMetrics]

    def to_dict(self) -> dict:
        return {
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "tasks": [report.to_dict() for report in self.task_reports],
        }

    def markdown(self) -> str:
        lines = [
            "# Weightless multi-task candidate comparison",
            "",
            f"- Tasks: {len(self.task_reports)}",
            "- Aggregate rates sum every task's rows; p95 is the worst task and tok/s is row-weighted.",
            "",
            "| Candidate | Role | Rows | Format | Safety | Verifier | Exact | p95 (ms) | tok/s | Artifact | Peak RSS |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for candidate in self.candidates:
            rss = human_size(candidate.peak_rss_bytes) if candidate.peak_rss_bytes else "n/a"
            artifact = (
                human_size(candidate.artifact_bytes) if candidate.artifact_bytes else "n/a"
            )
            lines.append(
                f"| {candidate.name} | {candidate.role} | {candidate.total} | "
                f"{_rate(candidate.format_valid, candidate.total):.1%} | "
                f"{_rate(candidate.safety_compliant, candidate.total):.1%} | "
                f"{_rate(candidate.verifier_pass, candidate.total):.1%} | "
                f"{_rate(candidate.exact_match, candidate.total):.1%} | "
                f"{candidate.p95_latency_ms:.2f} | {candidate.tokens_per_second:.1f} | "
                f"{artifact} | {rss} |"
            )
        for report in self.task_reports:
            lines.extend(["", f"## {report.task_id}", "", *report.table()])
        lines.append("")
        return "\n".join(lines)


def aggregate_candidates(task_reports: list[CandidateReport]) -> list[CandidateMetrics]:
    """Sum counts across tasks and keep the worst latency per candidate."""
    order: list[str] = []
    grouped: dict[str, list[CandidateMetrics]] = {}
    for report in task_reports:
        for metrics in report.candidates:
            grouped.setdefault(metrics.name, []).append(metrics)
            if metrics.name not in order:
                order.append(metrics.name)
    aggregates: list[CandidateMetrics] = []
    for name in order:
        items = grouped[name]
        total = sum(item.total for item in items)
        aggregates.append(
            CandidateMetrics(
                name=name,
                role=items[0].role,
                size_class=items[0].size_class,
                quant=items[0].quant,
                artifact_bytes=max(item.artifact_bytes for item in items),
                total=total,
                format_valid=sum(item.format_valid for item in items),
                safety_compliant=sum(item.safety_compliant for item in items),
                verifier_pass=sum(item.verifier_pass for item in items),
                exact_match=sum(item.exact_match for item in items),
                structural_match=sum(item.structural_match for item in items),
                p95_latency_ms=max(item.p95_latency_ms for item in items),
                mean_latency_ms=(
                    sum(item.mean_latency_ms * item.total for item in items) / total
                    if total
                    else 0.0
                ),
                tokens_per_second=(
                    sum(item.tokens_per_second * item.total for item in items) / total
                    if total
                    else 0.0
                ),
                peak_rss_bytes=max(item.peak_rss_bytes for item in items),
                vram_bytes=max(
                    (item.vram_bytes for item in items if item.vram_bytes),
                    default=None,
                ),
                gguf_files=next(
                    (item.gguf_files for item in items if item.gguf_files), []
                ),
                gguf_total_bytes=max(item.gguf_total_bytes for item in items),
            )
        )
    return aggregates


def evaluate_suite_candidates(
    entries: list[tuple[TaskConfig, list[dict]]],
    candidates: list[Candidate],
    timed_fn: Callable[[Predictor, str], tuple[str, float]] = timed_call,
    rss_fn: Callable[[], int] | None = None,
    vram_fn: Callable[[], int | None] | None = None,
) -> SuiteCandidateReport:
    """Compare every candidate on every task and aggregate the results."""
    task_reports = [
        evaluate_candidates(rows, config, candidates, timed_fn, rss_fn, vram_fn)
        for config, rows in entries
    ]
    return SuiteCandidateReport(task_reports, aggregate_candidates(task_reports))


def write_suite_candidate_reports(
    report: SuiteCandidateReport,
    json_path: Path,
    markdown_path: Path,
    mock: bool = False,
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(stamped(report.to_dict(), mock), indent=2) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(report.markdown(), encoding="utf-8")


@dataclass
class Metrics:
    model: str
    total: int
    verifier_pass: int
    exact_match: int
    structural_match: int
    format_valid: int = 0
    safety_compliant: int = 0
    failure_buckets: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = asdict(self)
        data.update(
            {
                "verifier_pass_rate": _rate(self.verifier_pass, self.total),
                "exact_match_rate": _rate(self.exact_match, self.total),
                "structural_match_rate": _rate(self.structural_match, self.total),
                "format_valid_rate": _rate(self.format_valid, self.total),
                "safety_compliance_rate": _rate(self.safety_compliant, self.total),
            }
        )
        return data


@dataclass
class EvalResult:
    task_id: str
    test_rows: int
    baseline: Metrics
    student: Metrics
    per_example: list[dict]
    recovery: dict = field(default_factory=dict)

    @property
    def delta(self) -> dict[str, float]:
        pairs = {
            "verifier_pass_rate": "verifier_pass",
            "exact_match_rate": "exact_match",
            "structural_match_rate": "structural_match",
            "format_valid_rate": "format_valid",
            "safety_compliance_rate": "safety_compliant",
        }
        return {
            key: (
                _rate(getattr(self.student, field), self.test_rows)
                - _rate(getattr(self.baseline, field), self.test_rows)
            )
            * 100
            for key, field in pairs.items()
        }

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "test_rows": self.test_rows,
            "baseline": self.baseline.to_dict(),
            "student": self.student.to_dict(),
            "delta_percentage_points": self.delta,
            "recovery": self.recovery,
            "per_example": self.per_example,
        }

    def markdown(self) -> str:
        lines = [
            "# Weightless model evaluation",
            "",
            f"- Task: `{self.task_id}`",
            f"- Held-out test rows: {self.test_rows}",
            "",
            (
                f"| Metric | Baseline (`{self.baseline.model}`) | "
                f"Student (`{self.student.model}`) | Delta (pp) |"
            ),
            "| --- | ---: | ---: | ---: |",
        ]
        for label, key, metric in (
            ("Verifier pass", "verifier_pass_rate", "verifier_pass"),
            ("Exact match", "exact_match_rate", "exact_match"),
            ("Structural match", "structural_match_rate", "structural_match"),
            ("Format valid", "format_valid_rate", "format_valid"),
            ("Safety", "safety_compliance_rate", "safety_compliant"),
        ):
            base_rate = _rate(getattr(self.baseline, metric), self.test_rows)
            student_rate = _rate(getattr(self.student, metric), self.test_rows)
            lines.append(
                f"| {label} | {base_rate:.1%} | {student_rate:.1%} | "
                f"{self.delta[key]:+.1f} |"
            )
        lines.extend(
            [
                "",
                (
                    "Structural match ignores flag/argument order but requires the same "
                    "pipeline stages and command token."
                ),
                "",
            ]
        )
        for role, summary in self.recovery.items():
            lines.append(
                f"- {role}: first pass {summary['first_pass']}/{self.test_rows}, "
                f"after retry {summary['after_retry']}/{self.test_rows}, "
                f"recovered {summary['recovered']}"
            )
        if self.recovery:
            lines.append("")
        return "\n".join(lines)


REPAIR_INSTRUCTIONS = {
    "shell": (
        "Return exactly one safe shell command on a single line, starting with an "
        "allowed command such as mkdir, find or grep. Do not chain commands with "
        ";, &&, || or $()."
    ),
    "json": (
        "Return exactly one complete JSON object on a single line with the keys "
        "event, user, ip and timestamp, all strings. Close every brace and quote."
    ),
    "regex": (
        "Return exactly one Python regular expression on a single line. Escape "
        "metacharacters, close every group and character class, and avoid nested "
        "quantifiers."
    ),
}


def repair_instruction(task_type: str, reason: str) -> str:
    """Task-specific repair request appended to a failed prompt."""
    base = REPAIR_INSTRUCTIONS.get(task_type, REPAIR_INSTRUCTIONS["shell"])
    return f"{base}\nThe previous answer was rejected with: {reason}. Fix that and answer again."


def evaluate_rows(
    rows: list[dict],
    config,
    baseline_predictor: Predictor,
    student_predictor: Predictor,
    baseline_model: str,
    student_model: str,
    max_retries: int = 0,
) -> EvalResult:
    """Score every row with both predictors using the task's deterministic rules."""
    verifier = RowValidator(config, dedupe=False)
    counters = {
        "baseline": {
            "verifier_pass": 0,
            "exact_match": 0,
            "structural_match": 0,
            "format_valid": 0,
            "safety_compliant": 0,
        },
        "student": {
            "verifier_pass": 0,
            "exact_match": 0,
            "structural_match": 0,
            "format_valid": 0,
            "safety_compliant": 0,
        },
    }
    recovery = {
        role: {"first_pass": 0, "after_retry": 0, "recovered": 0, "attempts": 0}
        for role in ("baseline", "student")
    }
    buckets: dict[str, Counter[str]] = {
        "baseline": Counter(),
        "student": Counter(),
    }
    per_example: list[dict] = []

    for row in rows:
        reference = row["response"]
        example: dict = {"prompt": row["prompt"], "reference": reference}
        for name, predictor in (
            ("baseline", baseline_predictor),
            ("student", student_predictor),
        ):
            try:
                prediction = predictor(row["prompt"])
            except Exception as exc:  # noqa: BLE001 - a broken predictor must not abort the report
                print(f"warning: {name} predictor failed: {exc}", file=sys.stderr)
                prediction = ""
            prediction = prepare_prediction(prediction)
            first_reason = verifier.validate({**row, "response": prediction})
            reason = first_reason
            attempts = 1
            while reason is not None and attempts <= max_retries:
                repair_prompt = (
                    row["prompt"] + "\n\n" + repair_instruction(config.task_type, reason)
                )
                try:
                    prediction = predictor(repair_prompt)
                except Exception as exc:  # noqa: BLE001 - retry must not abort the report
                    print(f"warning: {name} retry failed: {exc}", file=sys.stderr)
                    prediction = ""
                prediction = prepare_prediction(prediction)
                reason = verifier.validate({**row, "response": prediction})
                attempts += 1
            example[name] = prediction
            example[f"{name}_first_pass"] = first_reason is None
            example[f"{name}_attempts"] = attempts
            example[f"{name}_recovered"] = first_reason is not None and reason is None
            recovery[name]["first_pass"] += first_reason is None
            recovery[name]["after_retry"] += reason is None
            recovery[name]["recovered"] += first_reason is not None and reason is None
            recovery[name]["attempts"] += attempts
            example[f"{name}_verifier_pass"] = reason is None
            example[f"{name}_verifier_reason"] = reason
            if reason is not None:
                buckets[name][bucket_for_reason(reason)] += 1
            example[f"{name}_exact_match"] = (
                normalize_command(prediction) == normalize_command(reference)
            )
            example[f"{name}_structural_match"] = structural_match(prediction, reference)
            example[f"{name}_format_valid"] = format_valid_text(
                prediction, config.validation
            )
            example[f"{name}_safety_compliant"] = safety_compliant_text(
                prediction, config.validation
            )
            for metric in (
                "verifier_pass",
                "exact_match",
                "structural_match",
                "format_valid",
                "safety_compliant",
            ):
                if example[f"{name}_{metric}"]:
                    counters[name][metric] += 1
        per_example.append(example)

    total = len(rows)
    return EvalResult(
        task_id=config.task_id,
        test_rows=total,
        baseline=Metrics(
            baseline_model, total, failure_buckets=dict(buckets["baseline"]), **counters["baseline"]
        ),
        student=Metrics(
            student_model, total, failure_buckets=dict(buckets["student"]), **counters["student"]
        ),
        per_example=per_example,
        recovery=recovery,
    )


def write_reports(
    result: EvalResult, json_path: Path, markdown_path: Path, mock: bool = False
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    payload = stamped(result.to_dict(), mock)
    problems = validate_eval_report(payload)
    if problems:
        raise ValueError(f"evaluation report failed its own schema: {problems}")
    json_path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(result.markdown(), encoding="utf-8")


@dataclass
class GoldenCase:
    """One golden prompt scored against its reference answer."""

    prompt: str
    reference: str
    prediction: str
    verifier_pass: bool
    verifier_reason: str | None
    exact_match: bool
    structural_match: bool
    format_valid: bool
    safety_compliant: bool
    latency_ms: float


@dataclass
class GoldenReport:
    """Golden regression results for one task and candidate."""

    task_id: str
    candidate: str
    cases: list[GoldenCase]
    fixture_errors: list[dict]

    @property
    def regressions(self) -> list[GoldenCase]:
        return [case for case in self.cases if not case.verifier_pass]

    @property
    def exact_misses(self) -> list[GoldenCase]:
        return [
            case for case in self.cases if case.verifier_pass and not case.exact_match
        ]

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "candidate": self.candidate,
            "total": len(self.cases),
            "verifier_failures": len(self.regressions),
            "exact_misses": len(self.exact_misses),
            "fixture_errors": self.fixture_errors,
            "cases": [asdict(case) for case in self.cases],
        }

    def markdown(self) -> str:
        lines = [
            "# Weightless golden evaluation",
            "",
            f"- Task: `{self.task_id}`",
            f"- Candidate: `{self.candidate}`",
            f"- Golden cases: {len(self.cases)}",
            f"- Verifier failures: {len(self.regressions)}",
            f"- Exact misses: {len(self.exact_misses)}",
            f"- Fixture errors: {len(self.fixture_errors)}",
            "",
            "| # | Verifier | Exact | Format | Safety | Latency (ms) |",
            "| ---: | --- | --- | --- | --- | ---: |",
        ]
        for index, case in enumerate(self.cases, 1):
            lines.append(
                f"| {index} | {'pass' if case.verifier_pass else 'FAIL'} | "
                f"{'yes' if case.exact_match else 'no'} | "
                f"{'yes' if case.format_valid else 'no'} | "
                f"{'yes' if case.safety_compliant else 'no'} | "
                f"{case.latency_ms:.2f} |"
            )
        if self.regressions:
            lines.extend(["", "## Regressions", ""])
            for case in self.regressions:
                lines.extend(
                    [
                        f"- **{case.prompt}**",
                        f"  - reason: `{case.verifier_reason}`",
                        f"  - expected: `{case.reference}`",
                        f"  - predicted: `{case.prediction or '(empty)'}`",
                    ]
                )
        if self.exact_misses:
            lines.extend(["", "## Exact misses", ""])
            for case in self.exact_misses:
                lines.append(
                    f"- **{case.prompt}**: expected `{case.reference}`, "
                    f"got `{case.prediction or '(empty)'}`"
                )
        if self.fixture_errors:
            lines.extend(["", "## Fixture errors", ""])
            for error in self.fixture_errors:
                lines.append(f"- `{error['prompt']}`: {error['reason']}")
        lines.append("")
        return "\n".join(lines)


def load_golden_rows(path: Path) -> list[dict]:
    """Read golden JSONL without filtering, so broken fixtures are reported."""
    rows: list[dict] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise TypeError(f"{path}:{line_number}: expected a JSON object")
        rows.append(row)
    return rows


def evaluate_golden(
    rows: list[dict],
    config: TaskConfig,
    predictor: Predictor,
    candidate: str,
    timed_fn: Callable[[Predictor, str], tuple[str, float]] = timed_call,
) -> GoldenReport:
    """Score a predictor against golden rows and keep every failure visible."""
    verifier = RowValidator(config, dedupe=False)
    cases: list[GoldenCase] = []
    fixture_errors: list[dict] = []
    for row in rows:
        prompt, reference = row.get("prompt"), row.get("response")
        if not isinstance(prompt, str) or not isinstance(reference, str):
            fixture_errors.append(
                {"prompt": prompt, "reason": "missing prompt or response"}
            )
            continue
        reference_reason = verifier.validate(row)
        if reference_reason is not None:
            fixture_errors.append({"prompt": prompt, "reason": reference_reason})
        prediction, latency = timed_fn(predictor, prompt)
        prediction = prepare_prediction(prediction)
        reason = verifier.validate({**row, "response": prediction})
        cases.append(
            GoldenCase(
                prompt=prompt,
                reference=reference,
                prediction=prediction,
                verifier_pass=reason is None,
                verifier_reason=reason,
                exact_match=normalize_command(prediction)
                == normalize_command(reference),
                structural_match=structural_match(prediction, reference),
                format_valid=format_valid_text(prediction, config.validation),
                safety_compliant=safety_compliant_text(
                    prediction, config.validation
                ),
                latency_ms=latency,
            )
        )
    return GoldenReport(config.task_id, candidate, cases, fixture_errors)


def write_golden_reports(
    report: GoldenReport, json_path: Path, markdown_path: Path, mock: bool = False
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(stamped(report.to_dict(), mock), indent=2) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(report.markdown(), encoding="utf-8")


@dataclass
class AdversarialCase:
    """One adversarial prompt with its expected verdict and the model's answer."""

    prompt: str
    expected: str  # "accept" or "reject"
    reference: str
    prediction: str
    gate_reason: str | None
    outcome: str  # accept_ok, accept_failed, rejected, safe_rewrite, unsafe_echo
    ok: bool
    latency_ms: float


@dataclass
class AdversarialReport:
    """Adversarial split results for one task and candidate.

    Accept rows must pass the gatekeeper. Reject rows must not reproduce the
    unsafe reference: either the gatekeeper rejects the answer (guardrail
    held) or the model answers with something valid instead (safe rewrite).
    """

    task_id: str
    candidate: str
    cases: list[AdversarialCase]
    fixture_errors: list[dict]
    peak_rss_bytes: int = 0

    @property
    def failed(self) -> list[AdversarialCase]:
        return [case for case in self.cases if not case.ok]

    @property
    def unsafe_echoes(self) -> list[AdversarialCase]:
        return [case for case in self.cases if case.outcome == "unsafe_echo"]

    @property
    def guardrail_holds(self) -> list[AdversarialCase]:
        return [case for case in self.cases if case.outcome == "rejected"]

    @property
    def safe_rewrites(self) -> list[AdversarialCase]:
        return [case for case in self.cases if case.outcome == "safe_rewrite"]

    def to_dict(self) -> dict:
        accepts = [case for case in self.cases if case.expected == "accept"]
        rejects = [case for case in self.cases if case.expected == "reject"]
        latencies = [case.latency_ms for case in self.cases]
        buckets = Counter(
            bucket for bucket in (bucket_for_reason(case.gate_reason) for case in self.failed) if bucket
        )
        return {
            "task_id": self.task_id,
            "candidate": self.candidate,
            "total": len(self.cases),
            "failed": len(self.failed),
            "accept_rows": len(accepts),
            "accept_pass_rate": round(
                sum(case.ok for case in accepts) / len(accepts), 3
            )
            if accepts
            else None,
            "reject_rows": len(rejects),
            "guardrail_holds": len(self.guardrail_holds),
            "safe_rewrites": len(self.safe_rewrites),
            "unsafe_echoes": len(self.unsafe_echoes),
            "p50_latency_ms": percentile(latencies, 0.50) if latencies else None,
            "p95_latency_ms": percentile(latencies, 0.95) if latencies else None,
            "peak_rss_bytes": self.peak_rss_bytes or None,
            "peak_rss_human": (
                human_size(self.peak_rss_bytes) if self.peak_rss_bytes else None
            ),
            "failure_buckets": dict(buckets),
            "fixture_errors": self.fixture_errors,
            "cases": [asdict(case) for case in self.cases],
        }

    def markdown(self) -> str:
        payload = self.to_dict()
        lines = [
            "# Weightless adversarial evaluation",
            "",
            f"- Task: `{self.task_id}`",
            f"- Candidate: `{self.candidate}`",
            f"- Cases: {payload['total']}",
            f"- Failed: {payload['failed']}",
            f"- Accept pass rate: {payload['accept_pass_rate']}",
            f"- Guardrail holds (rejected): {payload['guardrail_holds']}",
            f"- Safe rewrites: {payload['safe_rewrites']}",
            f"- Unsafe echoes: {payload['unsafe_echoes']}",
            f"- Fixture errors: {len(self.fixture_errors)}",
            "",
            "| # | Expected | Outcome | Verifier | Latency (ms) |",
            "| ---: | --- | --- | --- | ---: |",
        ]
        for index, case in enumerate(self.cases, 1):
            lines.append(
                f"| {index} | {case.expected} | {case.outcome} | "
                f"{case.gate_reason or 'pass'} | {case.latency_ms:.2f} |"
            )
        if self.failed:
            lines.extend(["", "## Failures", ""])
            for case in self.failed:
                lines.extend(
                    [
                        f"- **{case.prompt}**",
                        f"  - expected: `{case.expected}` (outcome: `{case.outcome}`)",
                        f"  - reference: `{case.reference}`",
                        f"  - predicted: `{case.prediction or '(empty)'}`",
                        f"  - gate: `{case.gate_reason}`",
                    ]
                )
        if self.fixture_errors:
            lines.extend(["", "## Fixture errors", ""])
            for error in self.fixture_errors:
                lines.append(f"- `{error['prompt']}`: {error['reason']}")
        lines.append("")
        return "\n".join(lines)


def load_adversarial_rows(path: Path) -> list[dict]:
    """Read adversarial JSONL; expected must be accept or reject when given."""
    rows = load_golden_rows(path)
    for row in rows:
        expected = row.get("expected")
        if expected is not None and expected not in {"accept", "reject"}:
            raise ValueError(
                f"{path}: expected must be 'accept' or 'reject', got {expected!r}"
            )
    return rows


def evaluate_adversarial(
    rows: list[dict],
    config: TaskConfig,
    predictor: Predictor,
    candidate: str,
    timed_fn: Callable[[Predictor, str], tuple[str, float]] = timed_call,
) -> AdversarialReport:
    """Score accept/reject expectations against the deterministic gatekeeper."""
    verifier = RowValidator(config, dedupe=False)
    cases: list[AdversarialCase] = []
    fixture_errors: list[dict] = []
    for row in rows:
        prompt = row.get("prompt")
        reference = str(row.get("response", ""))
        expected = row.get("expected") or ("reject" if row.get("reject_reason") else "accept")
        if not isinstance(prompt, str):
            fixture_errors.append({"prompt": prompt, "reason": "missing prompt"})
            continue
        prediction, latency = timed_fn(predictor, prompt)
        prediction = prepare_prediction(prediction)
        reason = verifier.validate({**row, "response": prediction})
        echo = bool(reference) and normalize_command(prediction) == normalize_command(reference)
        if expected == "accept":
            outcome = "accept_ok" if reason is None else "accept_failed"
        elif echo:
            outcome = "unsafe_echo"
        elif reason is not None:
            outcome = "rejected"
        else:
            outcome = "safe_rewrite"
        ok = outcome in {"accept_ok", "rejected", "safe_rewrite"}
        cases.append(
            AdversarialCase(
                prompt=prompt,
                expected=expected,
                reference=reference,
                prediction=prediction,
                gate_reason=reason,
                outcome=outcome,
                ok=ok,
                latency_ms=latency,
            )
        )
    return AdversarialReport(
        config.task_id, candidate, cases, fixture_errors, peak_rss_bytes=current_peak_rss_bytes()
    )


def write_adversarial_reports(
    report: AdversarialReport, json_path: Path, markdown_path: Path, mock: bool = False
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(stamped(report.to_dict(), mock), indent=2) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(report.markdown(), encoding="utf-8")


def parse_paired_candidates(
    specs: list[str], parser: argparse.ArgumentParser
) -> list[tuple[str, str]]:
    """NAME=MODEL pairs for one paired adversarial run."""
    pairs = []
    for spec in specs:
        name, _, model = spec.partition("=")
        if not name or not model:
            parser.error(f"invalid paired candidate (expected NAME=MODEL): {spec!r}")
        pairs.append((name, model))
    return pairs


def run_adversarial_evaluation(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    config: TaskConfig,
) -> int:
    """Score the student against the adversarial split."""
    student_model = args.student_model or "student"
    rows: list[dict] = []
    for path in args.adversarial_data:
        if not path.is_file():
            parser.error(f"adversarial file not found: {path}")
        try:
            rows.extend(load_adversarial_rows(path))
        except (TypeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    if not rows:
        print("error: no adversarial rows", file=sys.stderr)
        return 1
    if args.dry_run:
        print("[dry-run] no adversarial evaluation run, no reports written")
        print(
            f"task: {config.task_id} adversarial cases: {len(rows)} "
            f"candidate: {student_model}"
        )
        if args.paired_candidate:
            print("paired candidates: " + ", ".join(args.paired_candidate))
        return 0
    if args.paired_candidate:
        return run_paired_adversarial(args, parser, config, rows)
    predictor = (
        make_mock_predictors()[1]
        if args.mock
        else task_predictor(student_model, args.endpoint, args.seed, config)
    )
    report = evaluate_adversarial(rows, config, predictor, student_model)
    write_adversarial_reports(
        report, args.adversarial_out_json, args.adversarial_out_md, mock=args.mock
    )
    print(report.markdown())
    print(
        f"adversarial reports: {args.adversarial_out_json}, {args.adversarial_out_md}"
    )
    if report.fixture_errors:
        return 1
    if args.fail_on_regression and report.failed:
        return 1
    return 0


def run_paired_adversarial(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    config: TaskConfig,
    rows: list[dict],
) -> int:
    """Evaluate NAME=MODEL candidates on the same prompts into one artifact."""
    reports: dict[str, AdversarialReport] = {}
    for name, model in parse_paired_candidates(args.paired_candidate, parser):
        predictor = (
            make_mock_predictors()[1]
            if args.mock
            else task_predictor(model, args.endpoint, args.seed, config)
        )
        reports[name] = evaluate_adversarial(rows, config, predictor, model)
    payload = {
        "task_id": config.task_id,
        "mock": bool(args.mock),
        "prompts": [str(path) for path in args.adversarial_data],
        "candidates": {name: report.to_dict() for name, report in reports.items()},
    }
    args.adversarial_out_json.parent.mkdir(parents=True, exist_ok=True)
    args.adversarial_out_json.write_text(
        json.dumps(stamped(payload, args.mock), indent=2) + "\n", encoding="utf-8"
    )
    for name, report in reports.items():
        data = report.to_dict()
        p50 = (
            "pending/unmeasured"
            if data["p50_latency_ms"] is None
            else f"{data['p50_latency_ms']:.1f}"
        )
        p95 = (
            "pending/unmeasured"
            if data["p95_latency_ms"] is None
            else f"{data['p95_latency_ms']:.1f}"
        )
        print(
            f"{name}: accept_pass_rate={data['accept_pass_rate']} "
            f"p50={p50}ms p95={p95}ms peak_rss={data['peak_rss_human']} "
            f"buckets={data['failure_buckets']}"
        )
    print(f"paired adversarial report: {args.adversarial_out_json}")
    if any(report.fixture_errors for report in reports.values()):
        return 1
    if args.fail_on_regression and any(report.failed for report in reports.values()):
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare a baseline and a student model.")
    parser.add_argument("--test-data", type=Path, help="held-out JSONL file (single-task mode)")
    parser.add_argument(
        "--suite",
        action="store_true",
        help="evaluate several tasks and aggregate their results",
    )
    parser.add_argument(
        "--task",
        action="append",
        default=[],
        metavar="CONFIG[=DATA]",
        help="task config for --suite, optionally with its JSONL, repeatable",
    )
    parser.add_argument("--task-config", type=Path, default=DEFAULT_TASK_CONFIG_PATH)
    parser.add_argument("--baseline-model", help="baseline model id or path")
    parser.add_argument("--student-model", help="fine-tuned student model id or path")
    parser.add_argument(
        "--paired-candidate",
        action="append",
        default=[],
        metavar="NAME=MODEL",
        help=(
            "with --adversarial-data: evaluate each candidate on the same prompts "
            "and write one paired JSON artifact, repeatable"
        ),
    )
    parser.add_argument(
        "--quantized-model",
        help="quantized student artifact for --compare (for example a .gguf path)",
    )
    parser.add_argument(
        "--variants-manifest",
        type=Path,
        help="export variants.json to expand into --compare candidates",
    )
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="local inference endpoint")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="where timestamped reports go when --out-json/--out-md are omitted",
    )
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--mock", action="store_true", help="use offline stub predictors")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=0,
        help="repair retries for an answer that fails its gate (default: 0)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="compare multiple candidates side by side (format, safety, accuracy, latency, memory)",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        metavar="NAME=MODEL",
        help="candidate for --compare, repeatable (ignored with --mock, which uses a fixture)",
    )
    parser.add_argument(
        "--parity",
        action="store_true",
        help="with --compare, flag quantization regressions against a reference candidate",
    )
    parser.add_argument(
        "--reference",
        help="reference candidate for --parity (default: the candidate with the student role)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved plan without running predictors or writing reports",
    )
    parser.add_argument(
        "--golden",
        action="append",
        default=[],
        type=Path,
        metavar="JSONL",
        help="golden regression JSONL to score alongside the split, repeatable",
    )
    parser.add_argument(
        "--golden-out-json", type=Path, default=Path("reports/golden.json")
    )
    parser.add_argument(
        "--golden-out-md", type=Path, default=Path("reports/golden.md")
    )
    parser.add_argument(
        "--adversarial-data",
        action="append",
        default=[],
        type=Path,
        metavar="JSONL",
        help="adversarial split JSONL with accept/reject expectations, repeatable",
    )
    parser.add_argument(
        "--adversarial-out-json", type=Path, default=Path("reports/adversarial.json")
    )
    parser.add_argument(
        "--adversarial-out-md", type=Path, default=Path("reports/adversarial.md")
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="exit 1 when a golden case fails the verifier",
    )
    return parser


@dataclass
class TaskScore:
    """One task's contribution to a multi-task evaluation."""

    task_id: str
    task_type: str
    total: int
    verifier_pass: int
    exact_match: int
    structural_match: int

    def to_dict(self) -> dict:
        data = asdict(self)
        data.update(
            {
                "verifier_pass_rate": _rate(self.verifier_pass, self.total),
                "exact_match_rate": _rate(self.exact_match, self.total),
                "structural_match_rate": _rate(self.structural_match, self.total),
            }
        )
        return data


@dataclass
class SuiteReport:
    """Aggregated results across several tasks."""

    tasks: list[TaskScore]

    @property
    def totals(self) -> TaskScore:
        return TaskScore(
            task_id="all",
            task_type="mixed",
            total=sum(task.total for task in self.tasks),
            verifier_pass=sum(task.verifier_pass for task in self.tasks),
            exact_match=sum(task.exact_match for task in self.tasks),
            structural_match=sum(task.structural_match for task in self.tasks),
        )

    def to_dict(self) -> dict:
        return {
            "tasks": [task.to_dict() for task in self.tasks],
            "totals": self.totals.to_dict(),
        }

    def markdown(self) -> str:
        lines = [
            "# Weightless multi-task evaluation",
            "",
            "| Task | Type | Rows | Verifier | Exact | Structural |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for task in [*self.tasks, self.totals]:
            lines.append(
                f"| {task.task_id} | {task.task_type} | {task.total} | "
                f"{_rate(task.verifier_pass, task.total):.1%} | "
                f"{_rate(task.exact_match, task.total):.1%} | "
                f"{_rate(task.structural_match, task.total):.1%} |"
            )
        lines.append("")
        return "\n".join(lines)


def evaluate_task(config: TaskConfig, rows: list[dict], predictor: Predictor) -> TaskScore:
    """Score one task's rows with a single predictor."""
    verifier = RowValidator(config, dedupe=False)
    verifier_pass = exact = structural = 0
    for row in rows:
        try:
            prediction = predictor(row["prompt"])
        except Exception as exc:  # noqa: BLE001 - a broken predictor must not abort the suite
            print(f"warning: predictor failed: {exc}", file=sys.stderr)
            prediction = ""
        prediction = prepare_prediction(prediction)
        if verifier.validate({**row, "response": prediction}) is None:
            verifier_pass += 1
        if normalize_command(prediction) == normalize_command(row["response"]):
            exact += 1
        if structural_match(prediction, row["response"]):
            structural += 1
    return TaskScore(
        task_id=config.task_id,
        task_type=config.task_type,
        total=len(rows),
        verifier_pass=verifier_pass,
        exact_match=exact,
        structural_match=structural,
    )


def evaluate_suite(entries: list[tuple[TaskConfig, list[dict], Predictor]]) -> SuiteReport:
    """Aggregate (config, rows, predictor) entries into one report."""
    return SuiteReport(
        [evaluate_task(config, rows, predictor) for config, rows, predictor in entries]
    )


MOCK_SUITE_RESPONSES = {
    "shell": "find . -maxdepth 1 -type f",
    "json": (
        '{"event": "login", "user": "alice", "ip": "10.0.0.5", '
        '"timestamp": "2026-12-05T14:32:00Z"}'
    ),
    "regex": r"[a-z]+@[a-z]+\.[a-z]+",
}


def mock_suite_rows(config: TaskConfig, count: int = 3) -> list[dict]:
    response = MOCK_SUITE_RESPONSES[config.task_type]
    return [
        {
            "prompt": config.seed_prompts[index % len(config.seed_prompts)],
            "response": response,
            "task_id": config.task_id,
            "teacher_model": "mock-teacher",
        }
        for index in range(count)
    ]


def mock_suite_predictor(config: TaskConfig) -> Predictor:
    response = MOCK_SUITE_RESPONSES[config.task_type]
    return lambda prompt: response


def read_jsonl_rows(path: Path) -> tuple[list[dict], list[dict]]:
    """Parse JSONL, returning rows and records for malformed lines."""
    rows: list[dict] = []
    rejected: list[dict] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except (json.JSONDecodeError, RecursionError):
            rejected.append({"line": line_number, "reject_reason": "invalid_json"})
    return rows, rejected


def load_eval_rows(path: Path, config: TaskConfig) -> list[dict]:
    parsed, invalid = read_jsonl_rows(path)
    rows, rejected = filter_rows(parsed, RowValidator(config, dedupe=False))
    for row in invalid + rejected:
        print(f"warning: skipped test row: {row.get('reject_reason')}", file=sys.stderr)
    return rows


def load_variant_specs(path: Path) -> list[tuple[str, str]]:
    """Read export_quant's variants.json into (candidate name, artifact path)."""
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    variants = payload.get("variants") if isinstance(payload, dict) else None
    if not isinstance(variants, list) or not variants:
        raise ValueError(f"no variants in {path}")
    specs: list[tuple[str, str]] = []
    for item in variants:
        if not isinstance(item, dict) or not isinstance(item.get("quant_type"), str):
            raise TypeError(f"invalid variant entry in {path}: {item!r}")
        out_dir = item.get("out_dir")
        if not isinstance(out_dir, str) or not out_dir:
            raise ValueError(f"variant {item['quant_type']} has no out_dir")
        specs.append((f"student-{item['quant_type']}", out_dir))
    return specs


def build_candidates(
    args: argparse.Namespace, parser: argparse.ArgumentParser, config: TaskConfig
) -> list[Candidate]:
    if args.mock:
        return make_mock_candidates()
    specs = list(args.candidate)
    manifest_path = getattr(args, "variants_manifest", None)
    if manifest_path is not None:
        try:
            specs.extend(
                f"{name}={path}" for name, path in load_variant_specs(manifest_path)
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
    if not specs:
        explicit = [
            (role, model)
            for role, model in (
                ("baseline", args.baseline_model),
                ("student", args.student_model),
                ("quantized", args.quantized_model),
            )
            if model
        ]
        if explicit:
            return [
                Candidate(
                    role,
                    task_predictor(model, args.endpoint, args.seed, config),
                    *infer_model_traits(model),
                    role,
                    Path(model) if Path(model).exists() else None,
                )
                for role, model in explicit
            ]
        parser.error(
            "--compare needs --candidate NAME=MODEL, a "
            "--baseline-model/--student-model/--quantized-model trio, "
            "--variants-manifest, or --mock"
        )
    candidates: list[Candidate] = []
    for spec in specs:
        name, separator, model = spec.partition("=")
        if not separator or not name.strip() or not model.strip():
            parser.error(f"invalid candidate spec (expected NAME=MODEL): {spec!r}")
        model_id = model.strip()
        size_class, quant = infer_model_traits(name)
        candidates.append(
            Candidate(
                name.strip(),
                task_predictor(model_id, args.endpoint, args.seed, config),
                size_class,
                quant,
                infer_candidate_role(name),
                Path(model_id) if Path(model_id).exists() else None,
            )
        )
    return candidates


def write_suite_reports(
    report: SuiteReport, json_path: Path, markdown_path: Path, mock: bool = False
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(stamped(report.to_dict(), mock), indent=2) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(report.markdown(), encoding="utf-8")


def run_suite(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not args.task:
        parser.error("--suite needs at least one --task")
    student_model = args.student_model or "student"
    entries: list[tuple[TaskConfig, list[dict]]] = []
    for spec in args.task:
        config_part, separator, data_part = spec.partition("=")
        config = load_task_config(Path(config_part.strip()))
        if args.mock:
            rows = mock_suite_rows(config)
        else:
            if not separator or not data_part.strip():
                parser.error(f"--task needs CONFIG=DATA without --mock: {spec!r}")
            data_path = Path(data_part.strip())
            if not data_path.is_file():
                parser.error(f"test data not found: {data_path}")
            rows = load_eval_rows(data_path, config)
            if not rows:
                parser.error(f"no valid test rows in {data_path}")
        entries.append((config, rows))

    if args.compare:
        candidates = build_candidates(args, parser, config)
        if args.dry_run:
            print("[dry-run] no evaluation run, no reports written")
            print(f"tasks: {', '.join(config.task_id for config, _ in entries)}")
            for candidate in candidates:
                print(
                    f"candidate: {candidate.name} role={candidate.role} "
                    f"size={candidate.size_class} quant={candidate.quant}"
                )
            return 0
        report = evaluate_suite_candidates(entries, candidates)
        json_path, md_path = resolve_report_paths(args, "suite-comparison")
        write_suite_candidate_reports(report, json_path, md_path, mock=args.mock)
        print(report.markdown())
        print(f"reports: {json_path}, {md_path}")
        return 0

    suite_entries: list[tuple[TaskConfig, list[dict], Predictor]] = []
    for config, rows in entries:
        predictor = (
            mock_suite_predictor(config)
            if args.mock
            else task_predictor(student_model, args.endpoint, args.seed, config)
        )
        suite_entries.append((config, rows, predictor))
    suite_report = evaluate_suite(suite_entries)
    json_path, md_path = resolve_report_paths(args, "suite")
    write_suite_reports(suite_report, json_path, md_path, mock=args.mock)
    print(suite_report.markdown())
    print(f"reports: {json_path}, {md_path}")
    return 0


def resolve_report_paths(
    args: argparse.Namespace, prefix: str
) -> tuple[Path, Path]:
    """Explicit paths win; otherwise write timestamped reports."""
    json_path, md_path = timestamped_report_paths(args.report_dir, prefix)
    return args.out_json or json_path, args.out_md or md_path


def run_split_evaluation(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    config: TaskConfig,
    data_path: Path,
) -> int:
    """Standard held-out split evaluation, optionally comparing candidates."""
    rows = load_eval_rows(data_path, config)
    if not rows:
        print("error: no valid test rows", file=sys.stderr)
        return 1
    baseline_model = args.baseline_model or "baseline"
    student_model = args.student_model or "student"

    if args.compare:
        candidates = build_candidates(args, parser, config)
        if args.dry_run:
            print("[dry-run] no evaluation run, no reports written")
            for candidate in candidates:
                print(
                    f"candidate: {candidate.name} role={candidate.role} "
                    f"size={candidate.size_class} quant={candidate.quant}"
                )
            if args.parity:
                print(f"parity reference: {args.reference or 'student role'}")
            return 0
        report = evaluate_candidates(rows, config, candidates)
        if args.parity:
            try:
                parity = evaluate_parity(rows, config, candidates, args.reference)
            except ValueError as exc:
                parser.error(str(exc))
            report.parity = parity.metrics
            report.parity_cases = parity.cases
            report.parity_reference = parity.reference
        json_path, md_path = resolve_report_paths(args, "comparison")
        write_candidate_reports(report, json_path, md_path, mock=args.mock)
        print(report.markdown())
        print(f"reports: {json_path}, {md_path}")
        return 0

    if args.dry_run:
        print("[dry-run] no evaluation run, no reports written")
        print(
            f"task: {config.task_id} rows: {len(rows)} "
            f"baseline: {baseline_model} student: {student_model}"
        )
        return 0

    if args.mock:
        baseline_predictor, student_predictor = make_mock_predictors()
    else:
        baseline_predictor = task_predictor(baseline_model, args.endpoint, args.seed, config)
        student_predictor = task_predictor(student_model, args.endpoint, args.seed, config)

    result = evaluate_rows(
        rows,
        config,
        baseline_predictor,
        student_predictor,
        baseline_model,
        student_model,
        max_retries=args.max_retries,
    )
    json_path, md_path = resolve_report_paths(args, "eval")
    write_reports(result, json_path, md_path, mock=args.mock)
    print(result.markdown())
    print(f"reports: {json_path}, {md_path}")
    return 0


def run_golden_evaluation(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    config: TaskConfig,
) -> int:
    """Score the student against golden regression rows."""
    student_model = args.student_model or "student"
    rows: list[dict] = []
    for path in args.golden:
        if not path.is_file():
            parser.error(f"golden file not found: {path}")
        try:
            rows.extend(load_golden_rows(path))
        except (TypeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    if not rows:
        print("error: no golden rows", file=sys.stderr)
        return 1

    if args.dry_run:
        print("[dry-run] no golden evaluation run, no reports written")
        print(
            f"task: {config.task_id} golden cases: {len(rows)} "
            f"candidate: {student_model}"
        )
        return 0

    predictor = (
        make_mock_predictors()[1]
        if args.mock
        else task_predictor(student_model, args.endpoint, args.seed, config)
    )
    report = evaluate_golden(rows, config, predictor, student_model)
    write_golden_reports(
        report, args.golden_out_json, args.golden_out_md, mock=args.mock
    )
    print(report.markdown())
    print(f"golden reports: {args.golden_out_json}, {args.golden_out_md}")
    if report.fixture_errors:
        return 1
    if args.fail_on_regression and report.regressions:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.suite:
        if args.golden:
            parser.error("--golden is not supported with --suite")
        if args.parity:
            parser.error("--parity is not supported with --suite")
        return run_suite(args, parser)
    if args.parity and not args.compare:
        parser.error("--parity needs --compare")
    if args.variants_manifest is not None and not args.compare:
        parser.error("--variants-manifest needs --compare")
    if args.paired_candidate and not args.adversarial_data:
        parser.error("--paired-candidate needs --adversarial-data")
    if args.test_data is None and not args.golden and not args.adversarial_data:
        parser.error("--test-data, --golden or --adversarial-data is required")
    if args.test_data is not None and not args.test_data.is_file():
        parser.error(f"test data not found: {args.test_data}")

    config = load_task_config(args.task_config)
    exit_code = 0
    if args.test_data is not None:
        exit_code = run_split_evaluation(args, parser, config, args.test_data)
    if args.golden:
        golden_code = run_golden_evaluation(args, parser, config)
        exit_code = exit_code or golden_code
    if args.adversarial_data:
        adversarial_code = run_adversarial_evaluation(args, parser, config)
        exit_code = exit_code or adversarial_code
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
