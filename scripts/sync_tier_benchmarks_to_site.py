#!/usr/bin/env python3
"""Tier benchmark site sync entry point.

Runs bench_targets.py across the hardware tiers, verifies release metadata
checksums (weights/GGUFs excluded, never hashed), syncs the site payload,
checks it, and runs pytest plus the quality gate. The implementation lives in
`scripts/release_site_benchmarks.py`: one enforcement path for explicit
unmeasured/pending labels, the D:/C: storage policy and weight exclusion, with
this module providing the stable "tier sync" command name and report file.

Same flags: `--quants`, `--tiers`, `--model-dir`, `--benchmarks-dir`,
`--site-data`, `--output-dir`, `--mock`, `--dry-run`.

Usage:
    python scripts/sync_tier_benchmarks_to_site.py --dry-run
    python scripts/sync_tier_benchmarks_to_site.py --mock
    python scripts/sync_tier_benchmarks_to_site.py \
        --quants q4_k_m,q8_0 --model-dir D:\\Weightless\\v0.1.0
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

from scripts.release_site_benchmarks import (
    DEFAULT_BENCHMARKS_DIR,
    DEFAULT_MODEL_DIR,
    DEFAULT_SITE_DATA,
    QUANTS,
    TIERS,
    build,
    build_parser,
    plan,
    run,
)

REPORT_NAME = "sync-tier-benchmarks-to-site.json"
__all__ = [
    "DEFAULT_BENCHMARKS_DIR",
    "DEFAULT_MODEL_DIR",
    "DEFAULT_SITE_DATA",
    "QUANTS",
    "REPORT_NAME",
    "TIERS",
    "build",
    "build_parser",
    "main",
    "plan",
    "run",
]


def main(argv: list[str] | None = None, runner=subprocess.run) -> int:
    """Run the shared release pipeline, naming this entry point's report."""
    return run(argv, runner, report_name=REPORT_NAME)


if __name__ == "__main__":
    raise SystemExit(main())
