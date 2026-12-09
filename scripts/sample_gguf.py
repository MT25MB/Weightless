#!/usr/bin/env python3
"""Sample a prompt from a GGUF or Ollama model and inspect the deterministic gate.

Prints the raw answer, the normalized answer (think blocks stripped) and the
gatekeeper verdict with the exact reason when rejected.

Usage:
    python scripts/sample_gguf.py --task cli_helper --quant Q4_K_M `
        --prompt "list log files larger than 100MB"
    python scripts/sample_gguf.py --task json_formatter --model qwen3.8:27b `
        --prompt "event=login user=a ip=10.0.0.5 time=t"
    python scripts/sample_gguf.py --task regex_builder --mock --prompt "emails"
    python scripts/sample_gguf.py --task cli_helper --quant Q8_0 `
        --server-url http://127.0.0.1:8080 --prompt "show listening ports"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts import eval_model as em
from scripts.filter_data import RowValidator
from scripts.generate_data import strip_think_tags
from weightless.router import QUANTS, WeightlessRouter
from weightless.task_schema import load_task_config

TASKS = ("cli_helper", "json_formatter", "regex_builder")
TASKS_DIR = REPO_ROOT / "configs" / "tasks"
DEFAULT_MODEL_DIR = Path(r"D:\Weightless\v0.1.0")
DEFAULT_ENDPOINT = "http://localhost:11434"
QUANT_MODELS = {"Q8_0": "weightless-v6-q8", "Q4_K_M": "weightless-v6-q4"}
MOCK_ANSWERS = {
    "cli_helper": "find . -type f",
    "json_formatter": (
        '{"event": "mock", "user": "mock", "ip": "127.0.0.1", '
        '"timestamp": "1970-01-01T00:00:00Z"}'
    ),
    "regex_builder": r"^[a-z]+$",
}


def mock_predictor(task: str, response: str | None):
    answer = response if response is not None else MOCK_ANSWERS[task]
    return lambda prompt: answer


def sample(task: str, prompts: list[str], predict) -> list[dict]:
    """Generate, normalize and validate one answer per prompt."""
    config = load_task_config(TASKS_DIR / f"{task}.yaml")
    validator = RowValidator(config, dedupe=False)
    results: list[dict] = []
    for prompt in prompts:
        start = time.perf_counter()
        try:
            raw = predict(prompt)
            error = None
        except Exception as exc:  # noqa: BLE001 - report, do not abort the batch
            raw, error = "", str(exc)
        latency_ms = (time.perf_counter() - start) * 1000
        normalized = strip_think_tags(raw)
        row = {
            "task_id": config.task_id,
            "teacher_model": "sampler",
            "prompt": prompt,
            "response": normalized,
        }
        reason = (
            validator.validate(row) if normalized else (error or "empty_output")
        )
        results.append(
            {
                "prompt": prompt,
                "raw": raw,
                "normalized": normalized,
                "verdict": "pass" if reason is None else reason,
                "latency_ms": round(latency_ms, 3),
            }
        )
    return results


def render(results: list[dict]) -> str:
    lines = []
    for result in results:
        lines.append(f"prompt:     {result['prompt']}")
        lines.append(f"raw:        {result['raw']!r}")
        lines.append(f"normalized: {result['normalized']!r}")
        lines.append(f"verdict:    {result['verdict']}")
        lines.append(f"latency:    {result['latency_ms']} ms")
        lines.append("")
    passed = sum(1 for result in results if result["verdict"] == "pass")
    lines.append(f"summary: {passed}/{len(results)} passed")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sample a prompt and inspect the deterministic gate."
    )
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--quant", default="Q4_K_M", choices=sorted(QUANTS))
    parser.add_argument(
        "--prompt", action="append", default=[], help="prompt to run, repeatable"
    )
    parser.add_argument("--model", help="served Ollama model (e.g. qwen3.8:27b)")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument(
        "--server-url", help="llama-server URL serving the selected GGUF"
    )
    parser.add_argument("--mock", action="store_true")
    parser.add_argument(
        "--mock-response", help="fixed answer used with --mock (for rejection checks)"
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.prompt:
        parser.error("at least one --prompt is required")

    if args.mock:
        predict = mock_predictor(args.task, args.mock_response)
        target = "mock"
    elif args.server_url:
        try:
            gguf = WeightlessRouter(home=args.model_dir).model_path(args.task, args.quant)
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        predict = em.make_http_predictor(
            str(gguf), args.server_url.rstrip("/") + "/v1", num_ctx=2048
        )
        target = f"{gguf} via {args.server_url}"
    else:
        model = args.model or QUANT_MODELS[args.quant]
        predict = em.make_http_predictor(model, args.endpoint, num_ctx=2048)
        target = f"{model} via {args.endpoint}"

    if args.dry_run:
        print("[dry-run] no model call, no output written")
        print(f"task={args.task} quant={args.quant} target={target}")
        for prompt in args.prompt:
            print(f"prompt: {prompt}")
        return 0

    print(render(sample(args.task, args.prompt, predict)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
