#!/usr/bin/env python3
"""Eval, parity and tier benchmark entry point.

Executes held-out `--compare --parity` and golden regression evaluations,
hardware-tier benchmarks and quantization profiling in one command. The
implementation lives in `scripts/run_parity_and_tier_bench.py`: one
enforcement path for think/fence stripping, the deterministic task verifiers,
explicit unmeasured/pending labels and the D:/C: storage policy, with this
module providing the stable "eval parity and tiers" command name and report
prefix.

Same flags: `--tasks`, `--variants`, `--tiers`, `--model-dir`, `--ollama-dir`,
`--benchmarks-dir`, `--site-data`, `--golden-dir`, `--test-data-dir`,
`--candidate`, `--endpoint`, `--seed`, `--output-dir`, `--mock`, `--dry-run`,
`--fail-on-regression`.

Usage:
    python scripts/run_eval_parity_and_tiers.py --dry-run
    python scripts/run_eval_parity_and_tiers.py --mock
    python scripts/run_eval_parity_and_tiers.py --tasks cli_helper \
        --variants q4_k_m,q8_0 --tiers tier0_local_rig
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

from scripts.run_parity_and_tier_bench import (
    DEFAULT_BENCHMARKS_DIR,
    DEFAULT_GOLDEN_DIR,
    DEFAULT_MODEL_DIR,
    DEFAULT_OLLAMA_DIR,
    TASKS,
    TIERS,
    VARIANTS,
    build,
    build_parser,
    markdown,
    plan,
    resolve_output_dir,
    run,
    write_report,
)

REPORT_PREFIX = "eval-parity-tiers"
__all__ = [
    "DEFAULT_BENCHMARKS_DIR",
    "DEFAULT_GOLDEN_DIR",
    "DEFAULT_MODEL_DIR",
    "DEFAULT_OLLAMA_DIR",
    "REPORT_PREFIX",
    "TASKS",
    "TIERS",
    "VARIANTS",
    "build",
    "build_parser",
    "main",
    "markdown",
    "plan",
    "resolve_output_dir",
    "run",
    "write_report",
]


def main(
    argv: list[str] | None = None,
    runner=subprocess.run,
    *,
    predictor_for=None,
) -> int:
    """Run the shared combined pipeline, naming this entry point's report."""
    return run(argv, runner, predictor_for=predictor_for, prefix=REPORT_PREFIX)


if __name__ == "__main__":
    raise SystemExit(main())
