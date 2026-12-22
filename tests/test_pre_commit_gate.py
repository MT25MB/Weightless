"""The opt-in pre-commit gate: present, parses, read-only, no hook by default."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE = REPO_ROOT / "scripts" / "pre_commit_gate.ps1"
PROFILE = REPO_ROOT / "scripts" / "weightless_profile.ps1"


def test_the_gate_script_exists():
    assert GATE.is_file()


def test_the_gate_is_opt_in_and_never_installs_a_hook_by_default():
    text = GATE.read_text(encoding="utf-8")
    hook = REPO_ROOT / ".git" / "hooks" / "pre-commit"

    assert "[switch]$InstallHook" in text
    assert "if ($InstallHook)" in text
    hook_writes = [
        line for line in text.splitlines() if "Set-Content" in line and "hooks" in line
    ]
    assert hook_writes
    if hook.exists():
        assert "Installed by scripts/pre_commit_gate.ps1" in hook.read_text(
            encoding="utf-8", errors="replace"
        )


def test_the_gate_runs_the_documented_sequence_in_order():
    text = GATE.read_text(encoding="utf-8")
    positions = [
        text.index("git ls-files"),
        text.index("sync_site.py --check"),
        text.index("check_quality.py"),
        text.index("-m pytest"),
    ]

    assert positions == sorted(positions)
    assert "$LASTEXITCODE" in text


def test_the_gate_is_read_only_for_the_ledger_and_artifacts():
    text = GATE.read_text(encoding="utf-8")

    for writer in ("Out-File", "Add-Content", "Remove-Item", "Move-Item", "Copy-Item"):
        assert writer not in text, writer
    set_content = [line for line in text.splitlines() if "Set-Content" in line]
    assert set_content
    assert all("hooks" in line for line in set_content), set_content


def test_the_profile_exposes_the_gate_without_changing_wl_dry():
    text = PROFILE.read_text(encoding="utf-8")

    assert "Invoke-WeightlessPreCommitGate" in text
    assert "wl-gate" in text
    # wl-dry keeps its dry-run default: --execute is still appended only on request.
    assert "Invoke-WeightlessDryRun" in text
    assert "if ($Execute) {" in text


def test_include_distill_gates_is_opt_in():
    text = GATE.read_text(encoding="utf-8")

    assert "[switch]$IncludeDistillGates" in text
    # Default execution never reaches the distill wrapper: the invocation lives
    # only inside the switch block, and the gate itself references no distill fixture.
    block = text[
        text.index("if ($IncludeDistillGates)") : text.index("if ($InstallHook)")
    ]
    assert "invoke_distill_gates.ps1" in block
    assert "fixtures\\distill" not in text


def test_the_gate_wires_the_distill_wrapper_with_an_exit_check():
    text = GATE.read_text(encoding="utf-8")

    assert "invoke_distill_gates.ps1" in text
    assert "-ExecutionPolicy Bypass" in text
    block = text[
        text.index("if ($IncludeDistillGates)") : text.index("if ($InstallHook)")
    ]
    assert "$LASTEXITCODE" in block
    assert "exit $code" in block


def test_the_gate_keeps_powershell_51_syntax():
    text = GATE.read_text(encoding="utf-8")

    assert "&&" not in text
    assert "||" not in text
    assert "??" not in text
    assert not re.search(r"\?\s[^:\r\n]*:", text), "ternary operator found"


def test_a_training_config_path_is_opt_in():
    text = GATE.read_text(encoding="utf-8")

    assert "[string]$TrainingConfigPath" in text
    block = text[text.index("if (-not [string]::IsNullOrEmpty($TrainingConfigPath))"):]
    assert "validate_training_config.py" in block
    assert "--config $TrainingConfigPath" in block
    assert "--format json" in block
    assert "exit $code" in block
    # Default and -IncludeDistillGates runs never reach it: one reference only.
    assert text.count("validate_training_config.py") == 1


def test_the_wired_validator_accepts_the_repo_config():
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "validate_training_config.py"),
            "--config",
            str(REPO_ROOT / "configs" / "training" / "orpo_qlora_v0_4.json"),
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_the_wired_validator_rejects_a_missing_config(tmp_path):
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "validate_training_config.py"),
            "--config",
            str(tmp_path / "missing.json"),
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1


def test_the_gate_script_parses():
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell is not installed")
    env = {**os.environ, "WEIGHTLESS_PS_SCRIPT": str(GATE)}
    command = (
        "$tokens = $null; $errors = $null; "
        "[System.Management.Automation.Language.Parser]::ParseFile("
        "$env:WEIGHTLESS_PS_SCRIPT, [ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors.Count -gt 0) { "
        "$errors | ForEach-Object { [Console]::Error.WriteLine($_.Message) }; exit 1 }"
    )
    arguments = [shell, "-NoProfile", "-NonInteractive", "-Command", command]

    completed = subprocess.run(
        arguments, capture_output=True, text=True, timeout=120, env=env, check=False
    )

    assert completed.returncode == 0, completed.stderr
