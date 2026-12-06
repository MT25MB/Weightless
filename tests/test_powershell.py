"""Cross-platform checks for the PowerShell Ollama helper."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PS_SCRIPT = REPO_ROOT / "scripts" / "run_ollama.ps1"


def find_powershell() -> str | None:
    for name in ("pwsh", "powershell"):
        executable = shutil.which(name)
        if executable:
            return executable
    return None


def run_powershell(shell: str, arguments: list[str], env: dict | None = None):
    return subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


def test_powershell_helper_parses():
    shell = find_powershell()
    if shell is None:
        pytest.skip("PowerShell is not installed")
    env = {**os.environ, "WEIGHTLESS_PS_SCRIPT": str(PS_SCRIPT)}
    command = (
        "$tokens = $null; $errors = $null; "
        "[System.Management.Automation.Language.Parser]::ParseFile("
        "$env:WEIGHTLESS_PS_SCRIPT, [ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors.Count -gt 0) { "
        "$errors | ForEach-Object { [Console]::Error.WriteLine($_.Message) }; exit 1 }"
    )

    completed = run_powershell(shell, ["-Command", command], env=env)

    assert completed.returncode == 0, completed.stderr


def test_powershell_helper_mock_check_is_offline():
    shell = find_powershell()
    if shell is None:
        pytest.skip("PowerShell is not installed")

    arguments = ["-File", str(PS_SCRIPT), "-Action", "check", "-Mock"]
    if os.name == "nt":
        arguments = ["-ExecutionPolicy", "Bypass", *arguments]
    completed = run_powershell(shell, arguments)

    assert completed.returncode == 0, completed.stderr
    assert "mock mode" in completed.stdout.lower()
