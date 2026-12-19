#!/usr/bin/env python3
"""Minimal offline CLI: one prompt through the q4_k_m student, verified, never executed.

Loads the local GGUF from D:\\Weightless\\v0.1.0 (or a served model via
--model-path), strips think blocks and fences, runs the deterministic
cli_helper_v1 / shell_pipeline_v1 verifier, and prints the sanitized command.
Generated shell commands are never executed - the output is dry-run only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.filter_data import RowValidator
from scripts.generate_data import deterministic_mock_response, response_token_budget
from weightless.guardrails import strip_reasoning
from weightless.storage import drive_problems
from weightless.task_schema import load_task_config

TASKS_DIR = REPO_ROOT / "configs" / "tasks"
TASK_CONFIGS = {
    "cli_helper_v1": "cli_helper.yaml",
    "shell_pipeline_v1": "shell_pipeline.yaml",
}
DEFAULT_MODEL_PATH = Path(
    r"D:\Weightless\v0.1.0\artifacts\student-multi-v6\q4_k_m\student-multi-v6.q4_k_m.gguf"
)


class CliError(RuntimeError):
    """Raised when local inference cannot be performed."""


def infer(prompt: str, model_path: Path, max_tokens: int) -> str:
    """Complete one prompt with the local GGUF through the runtime runner."""
    from runtime.runner import RunnerError, local_generate

    try:
        return local_generate(prompt, model_path, max_tokens, backend="llama_cpp")
    except RunnerError as exc:
        raise CliError(str(exc)) from exc


def path_problems(model_path: Path, *, mock: bool) -> list[str]:
    """Models must live on D:; --mock labels a C: allowance for tests."""
    problems = drive_problems(model_path)
    if problems and mock:
        print(f"mock: C: path allowed for tests ({model_path})", file=sys.stderr)
        return []
    return problems


def run(args: argparse.Namespace) -> dict:
    config = load_task_config(TASKS_DIR / TASK_CONFIGS[args.task])
    max_tokens = args.max_tokens
    if max_tokens is None:
        max_tokens = response_token_budget(config, None)
    raw = (
        deterministic_mock_response(args.prompt)
        if args.mock
        else infer(args.prompt, args.model_path, max_tokens)
    )
    cleaned = strip_reasoning(raw)
    validator = RowValidator(config, dedupe=False)
    reason = validator.validate(
        {
            "prompt": args.prompt,
            "response": cleaned,
            "task_id": config.task_id,
            "teacher_model": "local",
        }
    )
    return {
        "task": args.task,
        "prompt": args.prompt,
        "model_path": str(args.model_path),
        "mock": args.mock,
        "max_tokens": max_tokens,
        "raw_changed": raw != cleaned,
        "sanitized": cleaned,
        "passed": reason is None,
        "verdict": "pass" if reason is None else reason,
        "executed": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run one prompt through the local student, verify it, and print the "
            "sanitized command (dry-run: nothing is executed)."
        )
    )
    parser.add_argument("--task", choices=sorted(TASK_CONFIGS), default="cli_helper_v1")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--json", action="store_true", help="machine-readable result")
    parser.add_argument("--mock", action="store_true", help="offline deterministic answer")
    parser.add_argument(
        "--allow-c-drive",
        action="store_true",
        help="permit a C: model path (tests only)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    problems = path_problems(args.model_path, mock=args.mock or args.allow_c_drive)
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 2
    try:
        result = run(args)
    except CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["sanitized"])
        print(f"verifier: {result['verdict']} (dry-run: not executed)", file=sys.stderr)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
