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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import generate_data as gd  # noqa: E402
from scripts.filter_data import RowValidator, filter_rows  # noqa: E402
from weightless.task_schema import DEFAULT_TASK_CONFIG_PATH, load_task_config  # noqa: E402

DEFAULT_ENDPOINT = "http://localhost:11434"
DEFAULT_SEED = 42
Predictor = Callable[[str], str]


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


def make_http_predictor(model: str, endpoint: str, seed: int = DEFAULT_SEED) -> Predictor:
    """Predict with an OpenAI-compatible or Ollama local endpoint."""

    def predict(prompt: str) -> str:
        url, payload = gd.build_request(endpoint, model, prompt, seed)
        return gd.clean_response(gd.extract_response(gd.request_completion(url, payload)))

    return predict


def make_mock_predictors() -> tuple[Predictor, Predictor]:
    """Offline stand-ins: a weak baseline and a task-correct student."""
    return (
        lambda prompt: gd.MOCK_FALLBACK,
        lambda prompt: gd.deterministic_mock_response(prompt),
    )


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0


@dataclass
class Metrics:
    model: str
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
class EvalResult:
    task_id: str
    test_rows: int
    baseline: Metrics
    student: Metrics
    per_example: list[dict]

    @property
    def delta(self) -> dict[str, float]:
        keys = ("verifier_pass_rate", "exact_match_rate", "structural_match_rate")
        return {
            key: (
                _rate(getattr(self.student, key[:-5]), self.test_rows)
                - _rate(getattr(self.baseline, key[:-5]), self.test_rows)
            )
            * 100
            for key in keys
        }

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "test_rows": self.test_rows,
            "baseline": self.baseline.to_dict(),
            "student": self.student.to_dict(),
            "delta_percentage_points": self.delta,
            "per_example": self.per_example,
        }

    def markdown(self) -> str:
        lines = [
            "# Weightless model evaluation",
            "",
            f"- Task: `{self.task_id}`",
            f"- Held-out test rows: {self.test_rows}",
            "",
            f"| Metric | Baseline (`{self.baseline.model}`) | "
            f"Student (`{self.student.model}`) | Delta (pp) |",
            "| --- | ---: | ---: | ---: |",
        ]
        for label, key in (
            ("Verifier pass", "verifier_pass_rate"),
            ("Exact match", "exact_match_rate"),
            ("Structural match", "structural_match_rate"),
        ):
            base_rate = _rate(getattr(self.baseline, key[:-5]), self.test_rows)
            student_rate = _rate(getattr(self.student, key[:-5]), self.test_rows)
            lines.append(
                f"| {label} | {base_rate:.1%} | {student_rate:.1%} | "
                f"{self.delta[key]:+.1f} |"
            )
        lines.extend(
            [
                "",
                "Structural match ignores flag/argument order but requires the same "
                "pipeline stages and command token.",
                "",
            ]
        )
        return "\n".join(lines)


def evaluate_rows(
    rows: list[dict],
    config,
    baseline_predictor: Predictor,
    student_predictor: Predictor,
    baseline_model: str,
    student_model: str,
) -> EvalResult:
    """Score every row with both predictors using the task's deterministic rules."""
    verifier = RowValidator(config, dedupe=False)
    counters = {
        "baseline": {"verifier_pass": 0, "exact_match": 0, "structural_match": 0},
        "student": {"verifier_pass": 0, "exact_match": 0, "structural_match": 0},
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
            except Exception as exc:  # a broken predictor scores as an invalid output
                print(f"warning: {name} predictor failed: {exc}", file=sys.stderr)
                prediction = ""
            example[name] = prediction
            reason = verifier.validate({**row, "response": prediction})
            example[f"{name}_verifier_pass"] = reason is None
            example[f"{name}_verifier_reason"] = reason
            example[f"{name}_exact_match"] = (
                normalize_command(prediction) == normalize_command(reference)
            )
            example[f"{name}_structural_match"] = structural_match(prediction, reference)
            for metric in ("verifier_pass", "exact_match", "structural_match"):
                if example[f"{name}_{metric}"]:
                    counters[name][metric] += 1
        per_example.append(example)

    total = len(rows)
    return EvalResult(
        task_id=config.task_id,
        test_rows=total,
        baseline=Metrics(baseline_model, total, **counters["baseline"]),
        student=Metrics(student_model, total, **counters["student"]),
        per_example=per_example,
    )


def write_reports(result: EvalResult, json_path: Path, markdown_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(result.markdown(), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare a baseline and a student model.")
    parser.add_argument("--test-data", required=True, type=Path, help="held-out JSONL file")
    parser.add_argument("--task-config", type=Path, default=DEFAULT_TASK_CONFIG_PATH)
    parser.add_argument("--baseline-model", default="baseline")
    parser.add_argument("--student-model", default="student")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="local inference endpoint")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-json", type=Path, default=Path("reports/eval.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/eval.md"))
    parser.add_argument("--mock", action="store_true", help="use offline stub predictors")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.test_data.is_file():
        parser.error(f"test data not found: {args.test_data}")

    config = load_task_config(args.task_config)
    rows, rejected = filter_rows(
        [
            json.loads(line)
            for line in args.test_data.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ],
        RowValidator(config, dedupe=False),
    )
    for row in rejected:
        print(f"warning: skipped test row: {row.get('reject_reason')}", file=sys.stderr)
    if not rows:
        print("error: no valid test rows", file=sys.stderr)
        return 1

    if args.mock:
        baseline_predictor, student_predictor = make_mock_predictors()
    else:
        baseline_predictor = make_http_predictor(args.baseline_model, args.endpoint, args.seed)
        student_predictor = make_http_predictor(args.student_model, args.endpoint, args.seed)

    result = evaluate_rows(
        rows,
        config,
        baseline_predictor,
        student_predictor,
        args.baseline_model,
        args.student_model,
    )
    write_reports(result, args.out_json, args.out_md)
    print(result.markdown())
    print(f"reports: {args.out_json}, {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
