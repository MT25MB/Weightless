<#
.SYNOPSIS
Opt-in PowerShell 5.1 helpers for dry-run Weightless use.

.DESCRIPTION
This file is NOT loaded automatically and never edits your $PROFILE.
Dot-source it from your own profile or terminal session:

    . .\scripts\weightless_profile.ps1

Then:

    wl-dry -Prompt "list log files"
    Invoke-WeightlessDryRun -Task shell_pipeline_v1 -Prompt "count .log files" -AsJson

Every call wraps scripts\weightless_cli.py in its default dry-run mode: it
prints a verified command and NEVER executes it. Models load only from the
local D: stores.
#>

$script:WeightlessRepoRoot = Split-Path -Parent $PSScriptRoot
$script:WeightlessDefaultModel = 'D:\Weightless\v0.1.0\artifacts\student-multi-v6\q4_k_m\student-multi-v6.q4_k_m.gguf'

# Point Ollama at the D: store only when nothing is configured.
if ([string]::IsNullOrEmpty($env:OLLAMA_MODELS)) {
    $env:OLLAMA_MODELS = 'D:\OllamaModels'
}

function Invoke-WeightlessDryRun {
    [CmdletBinding()]
    param(
        [ValidateSet('cli_helper_v1', 'shell_pipeline_v1')]
        [string]$Task = 'cli_helper_v1',
        [Parameter(Mandatory = $true)]
        [string]$Prompt,
        [string]$ModelPath = $script:WeightlessDefaultModel,
        [switch]$AsJson
    )
    $cli = Join-Path $script:WeightlessRepoRoot 'scripts\weightless_cli.py'
    if (-not (Test-Path -LiteralPath $cli)) {
        Write-Error ("weightless_cli.py not found at {0}" -f $cli)
        return 1
    }
    $cliArguments = @(
        $cli,
        '--task', $Task,
        '--prompt', $Prompt,
        '--model-path', $ModelPath
    )
    if ($AsJson) {
        $cliArguments += '--json'
    }
    & python @cliArguments
    return $LASTEXITCODE
}

Set-Alias -Name wl-dry -Value Invoke-WeightlessDryRun -Scope Script
