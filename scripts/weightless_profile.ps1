<#
.SYNOPSIS
Opt-in PowerShell 5.1 helpers for dry-run Weightless release commands.

.DESCRIPTION
This file is NOT loaded automatically and never edits your $PROFILE.
Dot-source it from your own profile or terminal session:

    . .\scripts\weightless_profile.ps1

Then:

    wl-dry compare-fixtures
    wl-dry -Command sync-check
    wl-dry -Command compare-fixtures -Execute
    Invoke-WeightlessDryRun -Command compare -Arguments '--base','a.json','--candidate','b.json'

Every call wraps scripts\weightless_cli.py in its default dry-run mode: it
prints the resolved paths and the exact command and NEVER executes it unless
-Execute is passed explicitly. Trailing -Arguments are forwarded untouched.
The stores are only checked: nothing is written to C:, and
artifacts/benchmarks/ and docs/data/benchmarks.js are never mutated.
#>

$script:WeightlessRepoRoot = Split-Path -Parent $PSScriptRoot
$script:WeightlessHome = 'D:\Weightless\v0.1.0'
$script:OllamaModelsDir = 'D:\OllamaModels'

# Point Ollama at the D: store only when nothing is configured.
if ([string]::IsNullOrEmpty($env:OLLAMA_MODELS)) {
    $env:OLLAMA_MODELS = $script:OllamaModelsDir
}

function Test-WeightlessStore {
    <# Warn clearly (never write) when a store is off D: or still missing. #>
    param([string]$Name, [string]$Path, [string]$Expected)
    if ($Path -ne $Expected) {
        Write-Warning ("{0}={1}; expected {2} (nothing is written to C:)" -f $Name, $Path, $Expected)
        return $false
    }
    if (-not (Test-Path -LiteralPath $Path)) {
        Write-Warning ("{0}={1} does not exist yet" -f $Name, $Path)
        return $false
    }
    return $true
}

function Invoke-WeightlessDryRun {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)]
        [ValidateSet('preflight', 'eval-paired', 'compare', 'compare-fixtures', 'sync-check', 'manifest')]
        [string]$Command,
        [string[]]$Arguments = @(),
        [switch]$Execute
    )
    $cli = Join-Path $script:WeightlessRepoRoot 'scripts/weightless_cli.py'
    if (-not (Test-Path -LiteralPath $cli)) {
        Write-Error ("weightless_cli.py not found at {0}" -f $cli)
        return 1
    }
    $homePath = $env:WEIGHTLESS_HOME
    if ([string]::IsNullOrEmpty($homePath)) {
        $homePath = $script:WeightlessHome
    }
    [void](Test-WeightlessStore 'WEIGHTLESS_HOME' $homePath $script:WeightlessHome)
    [void](Test-WeightlessStore 'OLLAMA_MODELS' $env:OLLAMA_MODELS $script:OllamaModelsDir)
    # Forward every trailing argument untouched; --execute is appended only on request.
    $cliArguments = @($cli, $Command) + $Arguments
    if ($Execute) {
        $cliArguments += '--execute'
    }
    & python @cliArguments
    return $LASTEXITCODE
}

Set-Alias -Name wl-dry -Value Invoke-WeightlessDryRun -Scope Script

function Invoke-WeightlessPreCommitGate {
    <# Opt-in pre-commit gate: weight audit, then the three offline gates. #>
    [CmdletBinding()]
    param([switch]$InstallHook)
    $gate = Join-Path $script:WeightlessRepoRoot 'scripts/pre_commit_gate.ps1'
    if (-not (Test-Path -LiteralPath $gate)) {
        Write-Error ("pre_commit_gate.ps1 not found at {0}" -f $gate)
        return 1
    }
    $shell = 'pwsh'
    if (Get-Command powershell -ErrorAction SilentlyContinue) {
        $shell = 'powershell'
    }
    $gateArguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $gate, '-RepoRoot', $script:WeightlessRepoRoot)
    if ($InstallHook) {
        $gateArguments += '-InstallHook'
    }
    & $shell @gateArguments
    return $LASTEXITCODE
}

Set-Alias -Name wl-gate -Value Invoke-WeightlessPreCommitGate -Scope Script
