"""Integration check for the truncation-recovery script."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_script(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "test_truncation_recovery.py"), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_truncation_recovery_script_passes():
    result = run_script()

    assert result.returncode == 0, result.stdout + result.stderr
    assert "8/8 passed" in result.stdout


def test_truncation_recovery_dry_run_lists_cases():
    result = run_script("--dry-run")

    assert result.returncode == 0
    assert "[dry-run]" in result.stdout
    assert "cli_helper/chained destructive command is blocked" in result.stdout
