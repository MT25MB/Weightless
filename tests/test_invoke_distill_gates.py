"""The opt-in distill-gates wrapper: present, PS 5.1-safe, read-only, no hook."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE = REPO_ROOT / "scripts" / "invoke_distill_gates.ps1"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "offline-gates.yml"
FIXTURES = (
    "tests/fixtures/distill/failed_eval.json",
    "tests/fixtures/distill/clean_pairs.jsonl",
    "tests/fixtures/distill/truncated_pairs.jsonl",
)


def gate_text() -> str:
    return GATE.read_text(encoding="utf-8")


def test_the_gate_script_exists():
    assert GATE.is_file()


def test_the_gate_uses_only_powershell_51_syntax():
    text = gate_text()

    assert "&&" not in text
    assert "||" not in text
    assert "??" not in text
    assert not re.search(r"\?\s[^:\r\n]*:", text), "ternary operator found"
    assert "$LASTEXITCODE" in text


def test_the_gate_is_opt_in_and_never_writes_a_hook():
    text = gate_text()

    assert "never auto-loaded" in text.lower()
    assert "hooks" not in text.lower().replace("never mutates .git/hooks", "")
    for writer in ("Set-Content", "Out-File", "Add-Content", "Remove-Item", "New-Item"):
        assert writer not in text, writer


def test_fixture_paths_match_the_workflow():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    step = next(
        item
        for item in workflow["jobs"]["offline-gates"]["steps"]
        if item.get("name") == "Distillation dry run and dataset audit"
    )
    workflow_run = step["run"].replace("\\", "/")
    text = gate_text().replace("\\", "/")

    for fixture in FIXTURES:
        assert fixture in workflow_run, fixture
        assert fixture in text, fixture


def test_the_gate_runs_live_offline():
    shell = shutil.which("powershell") or shutil.which("pwsh")
    if shell is None:
        pytest.skip("PowerShell is not installed")
    completed = subprocess.run(
        [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(GATE)],
        capture_output=True,
        text=True,
        timeout=300,
        env=os.environ,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "distill gates passed" in completed.stdout
