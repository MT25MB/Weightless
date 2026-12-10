"""Shared fixtures for the offline suite."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_DIR = REPO_ROOT / "artifacts" / "benchmarks"


@pytest.fixture
def local_reports() -> Path:
    """The local benchmark reports.

    They are gitignored working-tree data, so a fresh clone (CI) has none:
    tests that need real reports skip instead of failing.
    """
    if not BENCHMARKS_DIR.is_dir() or not any(BENCHMARKS_DIR.rglob("*.json")):
        pytest.skip("local benchmark reports are not present (they are gitignored)")
    return BENCHMARKS_DIR
