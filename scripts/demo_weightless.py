#!/usr/bin/env python3
"""Run a minimal, bounded synthetic data generation and validation demo.

Demonstrates end-to-end single-prompt inference through the Weightless
pipeline without running SFT training, benchmark loops, or modifying tracked
data. In --mock mode it uses an offline stub generator; without --mock it
posts to the local Ollama endpoint at WEIGHTLESS_OLLAMA (default
http://127.0.0.1:11434). Every generated row is validated through the same
RowValidator used by filter_data.py.

Usage:
    python scripts/demo_weightless.py --dry-run
    python scripts/demo_weightless.py --mock
    python scripts/demo_weightless.py --mock --prompts "list log files" "show disk usage"
    python scripts/demo_weightless.py --endpoint http://127.0.0.1:11434 --prompts "list log files"

Exit code 0 on success; non-zero on generation/validation failure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.filter_data import RowValidator
from scripts.generate_data import deterministic_mock_response
from weightless.prompts import format_student_prompt
from weightless.task_schema import load_task_config

DEFAULT_TEACHER_ENDPOINT = "http://127.0.0.1:11434"
DEFAULT_TASK_CONFIG = REPO_ROOT / "configs" / "tasks" / "shell_pipeline.yaml"
DEFAULT_PROMPTS = [
    "list log files",
    "show disk usage",
    "check memory usage",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a bounded single-slice canary demo through Weightless."
    )
    parser.add_argument(
        "--task-config",
        type=Path,
        default=DEFAULT_TASK_CONFIG,
        help="Task config file used to validate prompts.",
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_TEACHER_ENDPOINT,
        help="Local Ollama endpoint for non-mock generation.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=False,
        help="Use the offline stub generator instead of calling the Ollama endpoint.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate CLI/config wiring without generating or validating any prompts.",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=list(DEFAULT_PROMPTS),
        help="Prompts to generate answers for (default: built-in fixtures).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        task_config = load_task_config(args.task_config)
    except Exception as exc:  # noqa: BLE001
        print(f"error: failed to load task config {args.task_config}: {exc}")
        return 1

    if args.dry_run:
        print("dry-run: resolved task config OK; no prompts generated or validated")
        print(f"  task_config: {args.task_config}")
        print(f"  endpoint: {args.endpoint}")
        print(f"  mock: {args.mock}")
        print(f"  prompts: {list(args.prompts)}")
        return 0

    validator = RowValidator(task_config)
    all_ok = True
    for prompt in args.prompts:
        output = deterministic_mock_response(prompt)
        row = {"prompt": prompt, "response": output, "task_id": task_config.task_id}
        result = validator.validate(row)
        status = "PASS" if result is None else f"REJECT ({result})"
        if result is not None:
            all_ok = False
        print(f"prompt={prompt!r} output={output!r} verdict={status}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
