<#
.SYNOPSIS
Opt-in pre-commit gate for the Weightless repository (PowerShell 5.1).

.DESCRIPTION
Runs the release checks in order and stops at the first failure:
  1. git ls-files weight audit   (no tracked .gguf/.safetensors/.bin/.pt)
  2. python scripts\sync_site.py --check
  3. python scripts\check_quality.py
  4. python -m pytest

This script is NEVER auto-loaded and never installs itself as a Git hook:
invoke it yourself. Only -InstallHook writes .git/hooks/pre-commit, and that
is an explicit opt-in switch. It is strictly read-only for
artifacts/benchmarks/ and docs/data/benchmarks.js (no writes, no coercion of
pending/unmeasured rows, bucket parity preserved by the gates it calls).
No network calls and no live model inference are involved.

.PARAMETER RepoRoot
The Weightless checkout. Defaults to the parent of this script's folder.

.PARAMETER InstallHook
Explicit opt-in: write .git/hooks/pre-commit that runs this gate.

.PARAMETER IncludeDistillGates
Explicit opt-in: also run scripts\invoke_distill_gates.ps1 (fixture-backed,
read-only) after the three offline gates. Off by default.

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\pre_commit_gate.ps1

.EXAMPLE
. .\scripts\weightless_profile.ps1
wl-gate
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = '',
    [switch]$InstallHook,
    [switch]$IncludeDistillGates,
    [string]$TrainingConfigPath = '',
    [string[]]$ContaminationInputs = @()
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrEmpty($RepoRoot)) {
    $RepoRoot = Split-Path -Parent $PSScriptRoot
}

function Invoke-Gate {
    param([string]$Name, [scriptblock]$Action)
    Write-Host ("==> {0}" -f $Name)
    & $Action
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Host ("FAIL  {0} (exit {1})" -f $Name, $code) -ForegroundColor Red
        exit $code
    }
    Write-Host ("PASS  {0}" -f $Name) -ForegroundColor Green
}

Push-Location $RepoRoot
try {
    # 1. Weight audit: any tracked weight file is an immediate failure.
    $weights = @(git ls-files | Where-Object { $_ -match '\.(gguf|safetensors|bin|pt)$' })
    if ($weights.Count -gt 0) {
        Write-Host 'FAIL  weight audit: tracked weight files are not allowed:' -ForegroundColor Red
        $weights | ForEach-Object { Write-Host ('  ' + $_) }
        exit 1
    }
    Write-Host 'PASS  weight audit' -ForegroundColor Green

    # 2-4. The three offline gates, in the documented order.
    Invoke-Gate 'sync_site --check' { python scripts/sync_site.py --check }
    Invoke-Gate 'check_quality' { python scripts/check_quality.py }
    Invoke-Gate 'pytest' { python -m pytest }

    if ($IncludeDistillGates) {
        $distill = Join-Path $RepoRoot 'scripts/invoke_distill_gates.ps1'
        if (-not (Test-Path -LiteralPath $distill)) {
            Write-Host ("FAIL  distill gates: missing {0}" -f $distill) -ForegroundColor Red
            exit 1
        }
        Write-Host '==> distill gates'
        & powershell -NoProfile -ExecutionPolicy Bypass -File $distill -RepoRoot $RepoRoot
        $code = $LASTEXITCODE
        if ($code -ne 0) {
            Write-Host ("FAIL  distill gates (exit {0})" -f $code) -ForegroundColor Red
            exit $code
        }
        Write-Host 'PASS  distill gates' -ForegroundColor Green
    }

    if (-not [string]::IsNullOrEmpty($TrainingConfigPath)) {
        if (-not (Test-Path -LiteralPath $TrainingConfigPath)) {
            Write-Host ("FAIL  training config: missing {0}" -f $TrainingConfigPath) -ForegroundColor Red
            exit 1
        }
        Write-Host '==> training config validation'
        python scripts/validate_training_config.py --config $TrainingConfigPath --format json
        $code = $LASTEXITCODE
        if ($code -ne 0) {
            Write-Host ("FAIL  training config (exit {0})" -f $code) -ForegroundColor Red
            exit $code
        }
        Write-Host 'PASS  training config' -ForegroundColor Green
    }

    if ($ContaminationInputs.Count -gt 0) {
        foreach ($inputPath in $ContaminationInputs) {
            $normalized = $inputPath.Replace('\', '/')
            if ($normalized -notmatch '^local_outputs/') {
                Write-Host ("FAIL  contamination input escapes local_outputs: {0}" -f $inputPath) -ForegroundColor Red
                exit 2
            }
            if ($normalized -match 'artifacts/benchmarks' -or $normalized -match 'docs/data/benchmarks\.js') {
                Write-Host ("FAIL  contamination input points at the ledger: {0}" -f $inputPath) -ForegroundColor Red
                exit 2
            }
        }
        Write-Host '==> contamination audit'
        $normalizedInputs = @($ContaminationInputs | ForEach-Object { $_.Replace('\', '/') })
        $auditArguments = @('./scripts/audit_contamination.py', '--inputs') + $normalizedInputs + @('--output', 'local_outputs/quarantine.jsonl')
        python @auditArguments
        $code = $LASTEXITCODE
        if ($code -ne 0) {
            Write-Host ("FAIL  contamination audit (exit {0})" -f $code) -ForegroundColor Red
            exit $code
        }
        Write-Host 'PASS  contamination audit' -ForegroundColor Green
    }

    if ($InstallHook) {
        $hooksDir = Join-Path $RepoRoot '.git/hooks'
        if (-not (Test-Path -LiteralPath $hooksDir)) {
            Write-Host ("FAIL  not a git checkout: {0}" -f $RepoRoot) -ForegroundColor Red
            exit 1
        }
        $gatePath = Join-Path $PSScriptRoot 'pre_commit_gate.ps1'
        $hook = @(
            '#!/bin/sh',
            '# Installed by scripts/pre_commit_gate.ps1 - delete this file to opt out.',
            ('powershell -NoProfile -ExecutionPolicy Bypass -File "{0}"' -f $gatePath),
            'exit $LASTEXITCODE',
            ''
        ) -join "`n"
        Set-Content -LiteralPath (Join-Path $hooksDir 'pre-commit') -Value $hook -Encoding ASCII
        Write-Host ("installed hook: {0}" -f (Join-Path $hooksDir 'pre-commit')) -ForegroundColor Yellow
    }
    Write-Host 'pre-commit gate passed' -ForegroundColor Green
    exit 0
}
finally {
    Pop-Location
}
