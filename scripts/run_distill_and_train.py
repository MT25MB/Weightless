#!/usr/bin/env python3
"""Distillation and LoRA training entry point.

Orchestrates teacher generation, deterministic filtering and deduplication,
an 80/10/10 split, LoRA SFT training and the q4_k_m/q8_0 quantization export.
The implementation lives in `scripts/run_live_distill_cycle.py`: one
enforcement path for think/fence stripping, the deterministic task verifiers,
the D:/C: storage policy and zero paid API calls, with this module providing
the stable "distill and train" command name and report file.

Same flags: `--tasks`, `--variants`, `--work-dir`, `--ollama-dir`,
`--samples-per-task`, `--student-model`, `--mock`, `--dry-run`.

Usage:
    python scripts/run_distill_and_train.py --dry-run
    python scripts/run_distill_and_train.py --mock --samples-per-task 8
    python scripts/run_distill_and_train.py --tasks cli_helper \
        --variants q4_k_m,q8_0 --samples-per-task 20
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from scripts.run_live_distill_cycle import (
    DEFAULT_OLLAMA_DIR,
    DEFAULT_SAMPLES_PER_TASK,
    DEFAULT_WORK_DIR,
    REPORT_SUBDIR,
    TASKS,
    VARIANTS,
    build,
    build_parser,
    plan,
    run,
)

REPORT_NAME = "run-distill-and-train.json"
__all__ = [
    "DEFAULT_OLLAMA_DIR",
    "DEFAULT_SAMPLES_PER_TASK",
    "DEFAULT_WORK_DIR",
    "REPORT_NAME",
    "REPORT_SUBDIR",
    "TASKS",
    "VARIANTS",
    "build",
    "build_parser",
    "main",
    "plan",
    "run",
]


def main(argv: list[str] | None = None, runner=subprocess.run) -> int:
    """Run the shared distillation cycle, naming this entry point's report."""
    return run(argv, runner, report_name=REPORT_NAME)


if __name__ == "__main__":
    raise SystemExit(main())
