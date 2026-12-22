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


def test_powershell_helper_pipeline_mock(tmp_path):
    shell = find_powershell()
    if shell is None:
        pytest.skip("PowerShell is not installed")
    work = tmp_path / "work"
    reports = tmp_path / "reports"
    arguments = [
        "-File", str(PS_SCRIPT), "-Action", "pipeline", "-Mock",
        "-WorkDir", str(work), "-ReportDir", str(reports), "-Count", "10",
    ]
    if os.name == "nt":
        arguments = ["-ExecutionPolicy", "Bypass", *arguments]

    completed = run_powershell(shell, arguments)

    assert completed.returncode == 0, completed.stderr
    assert (work / "pipeline_summary.json").is_file()
    assert list(reports.glob("eval-*.json"))
    assert list(reports.glob("benchmark-*.json"))


PREFLIGHT_SCRIPT = REPO_ROOT / "scripts" / "preflight_weightless.ps1"


def test_preflight_script_parses():
    shell = find_powershell()
    if shell is None:
        pytest.skip("PowerShell is not installed")
    env = {**os.environ, "WEIGHTLESS_PS_SCRIPT": str(PREFLIGHT_SCRIPT)}
    command = (
        "$tokens = $null; $errors = $null; "
        "[System.Management.Automation.Language.Parser]::ParseFile("
        "$env:WEIGHTLESS_PS_SCRIPT, [ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors.Count -gt 0) { "
        "$errors | ForEach-Object { [Console]::Error.WriteLine($_.Message) }; exit 1 }"
    )

    completed = run_powershell(shell, ["-Command", command], env=env)

    assert completed.returncode == 0, completed.stderr


def test_preflight_passes_offline_without_gates(tmp_path):
    shell = find_powershell()
    if shell is None:
        pytest.skip("PowerShell is not installed")
    arguments = [
        "-File", str(PREFLIGHT_SCRIPT),
        "-RepoRoot", str(REPO_ROOT),
        "-WeightlessHome", str(tmp_path),
        "-OllamaModelsDir", str(tmp_path),
        "-SkipGates",
    ]
    if os.name == "nt":
        arguments = ["-ExecutionPolicy", "Bypass", *arguments]

    env = {k: v for k, v in os.environ.items() if k != 'OLLAMA_MODELS'}
    completed = run_powershell(shell, arguments, env=env)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "preflight passed" in completed.stdout


def test_preflight_fails_on_a_missing_store(tmp_path):
    shell = find_powershell()
    if shell is None:
        pytest.skip("PowerShell is not installed")
    arguments = [
        "-File", str(PREFLIGHT_SCRIPT),
        "-RepoRoot", str(REPO_ROOT),
        "-WeightlessHome", str(tmp_path / "missing"),
        "-OllamaModelsDir", str(tmp_path),
        "-SkipGates",
    ]
    if os.name == "nt":
        arguments = ["-ExecutionPolicy", "Bypass", *arguments]

    env = {k: v for k, v in os.environ.items() if k != 'OLLAMA_MODELS'}
    completed = run_powershell(shell, arguments, env=env)

    assert completed.returncode == 1
    assert "FAIL" in completed.stdout


POSTRUN_SCRIPT = REPO_ROOT / "scripts" / "postrun_weightless.ps1"


def test_postrun_script_parses():
    shell = find_powershell()
    if shell is None:
        pytest.skip("PowerShell is not installed")
    env = {**os.environ, "WEIGHTLESS_PS_SCRIPT": str(POSTRUN_SCRIPT)}
    command = (
        "$tokens = $null; $errors = $null; "
        "[System.Management.Automation.Language.Parser]::ParseFile("
        "$env:WEIGHTLESS_PS_SCRIPT, [ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors.Count -gt 0) { "
        "$errors | ForEach-Object { [Console]::Error.WriteLine($_.Message) }; exit 1 }"
    )

    completed = run_powershell(shell, ["-Command", command], env=env)

    assert completed.returncode == 0, completed.stderr


def test_postrun_passes_offline_without_commands(tmp_path):
    shell = find_powershell()
    if shell is None:
        pytest.skip("PowerShell is not installed")
    arguments = [
        "-File", str(POSTRUN_SCRIPT), "-RepoRoot", str(REPO_ROOT),
        "-WeightlessHome", str(tmp_path), "-OllamaModelsDir", str(tmp_path),
        "-SkipCommands",
    ]
    if os.name == "nt":
        arguments = ["-ExecutionPolicy", "Bypass", *arguments]

    completed = run_powershell(shell, arguments)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "post-run passed" in completed.stdout


PROFILE_SCRIPT = REPO_ROOT / "scripts" / "weightless_profile.ps1"


def test_profile_helper_parses():
    shell = find_powershell()
    if shell is None:
        pytest.skip("PowerShell is not installed")
    env = {**os.environ, "WEIGHTLESS_PS_SCRIPT": str(PROFILE_SCRIPT)}
    command = (
        "$tokens = $null; $errors = $null; "
        "[System.Management.Automation.Language.Parser]::ParseFile("
        "$env:WEIGHTLESS_PS_SCRIPT, [ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors.Count -gt 0) { "
        "$errors | ForEach-Object { [Console]::Error.WriteLine($_.Message) }; exit 1 }"
    )

    completed = run_powershell(shell, ["-Command", command], env=env)

    assert completed.returncode == 0, completed.stderr


def test_profile_helper_defines_the_dry_run_function_and_alias():
    shell = find_powershell()
    if shell is None:
        pytest.skip("PowerShell is not installed")
    env = {k: v for k, v in os.environ.items() if k != "OLLAMA_MODELS"}
    env["WEIGHTLESS_PS_SCRIPT"] = str(PROFILE_SCRIPT)
    command = (
        "$env:OLLAMA_MODELS = $null; "
        ". $env:WEIGHTLESS_PS_SCRIPT; "
        "if (-not (Get-Command Invoke-WeightlessDryRun)) { exit 1 }; "
        "if (-not (Get-Command wl-dry)) { exit 1 }; "
        "if ($env:OLLAMA_MODELS -ne 'D:\\OllamaModels') { exit 1 }; "
        "$definition = (Get-Command Invoke-WeightlessDryRun).Definition; "
        "if ($definition -notmatch 'weightless_cli\\.py') { exit 1 }; "
        "'ok'"
    )

    if os.name == "nt":
        arguments = ["-ExecutionPolicy", "Bypass", "-Command", command]
    else:
        arguments = ["-Command", command]
    completed = run_powershell(shell, arguments, env=env)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "ok" in completed.stdout


def test_wl_dry_resolves_compare_fixtures():
    shell = find_powershell()
    if shell is None:
        pytest.skip("PowerShell is not installed")
    env = {k: v for k, v in os.environ.items() if k != "OLLAMA_MODELS"}
    env["WEIGHTLESS_PS_SCRIPT"] = str(PROFILE_SCRIPT)
    command = (
        ". $env:WEIGHTLESS_PS_SCRIPT; "
        "wl-dry compare-fixtures; "
        "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }"
    )
    if os.name == "nt":
        arguments = ["-ExecutionPolicy", "Bypass", "-Command", command]
    else:
        arguments = ["-Command", command]

    completed = run_powershell(shell, arguments, env=env)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "executed: no" in completed.stdout
    assert "compare_runs.py" in completed.stdout
