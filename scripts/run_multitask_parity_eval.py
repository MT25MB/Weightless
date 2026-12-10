#!/usr/bin/env python3
"""Multitask parity evaluation entry point.

Runs held-out compare/parity and golden regression checks for every requested
task (`cli_helper_v1`, `json_formatter_v1`, `regex_builder_v1`) across the
`q4_k_m` and `q8_0` variants. The implementation lives in
`scripts/run_eval_parity_check.py`: one enforcement path for think/fence
stripping, the deterministic task verifiers and the D:/C: storage policy, with
this module providing the stable "multitask" command name and report prefix.

Same flags: `--tasks`, `--variants`, `--work-dir`, `--ollama-dir`,
`--golden-dir`, `--test-data-dir`, `--candidate`, `--endpoint`, `--seed`,
`--mock`, `--dry-run`, `--fail-on-regression`.

Usage:
    python scripts/run_multitask_parity_eval.py --dry-run
    python scripts/run_multitask_parity_eval.py --mock
    python scripts/run_multitask_parity_eval.py --tasks cli_helper,json_formatter \
        --candidate q4_k_m=weightless-v6-q4 --candidate q8_0=weightless-v6-q8 \
        --fail-on-regression
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.run_eval_parity_check import (
    MOCK_LABEL,
    TASKS,
    VARIANTS,
    build,
    build_parser,
    plan,
    run,
    selected_tasks,
    selected_variants,
)

REPORT_PREFIX = "multitask-parity-eval"
__all__ = [
    "MOCK_LABEL",
    "REPORT_PREFIX",
    "TASKS",
    "VARIANTS",
    "build",
    "build_parser",
    "main",
    "plan",
    "run",
    "selected_tasks",
    "selected_variants",
]


def main(argv: list[str] | None = None) -> int:
    """Run the shared pipeline, naming the report for this entry point."""
    return run(argv, prefix=REPORT_PREFIX)


if __name__ == "__main__":
    raise SystemExit(main())
