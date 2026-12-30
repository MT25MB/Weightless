r"""Offline smoke tests for scripts/demo_weightless.py dry-run mode.

Invokes the demo CLI as a subprocess with --dry-run and asserts it exits
cleanly and prints a non-empty summary. No network/Ollama calls are made and
nothing is written to D:\Weightless\v0.1.0\local_outputs.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "demo_weightless.py"


def test_demo_dry_run_exits_zero_and_prints_summary():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--dry-run"],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"demo dry-run failed:\n{result.stdout}\n{result.stderr}"
    out = result.stdout + result.stderr
    assert "dry-run" in out.lower(), f"expected dry-run summary, got: {out!r}"
    print(out)


def test_demo_dry_run_writes_nothing():
    import hashlib

    output_dir = Path("D:/Weightless/v0.1.0/local_outputs")
    if not output_dir.is_dir():
        pytest.skip("the D: local_outputs directory is not available here")
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in output_dir.iterdir() if p.is_file()}

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--dry-run"],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"demo dry-run failed:\n{result.stdout}\n{result.stderr}"

    after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in output_dir.iterdir() if p.is_file()}
    assert before == after, "dry-run must not write any files to local_outputs"
