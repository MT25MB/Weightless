#Requires -Version 5.1
<#
.SYNOPSIS
  Check or start local Ollama, then run Weightless generation or evaluation.

.DESCRIPTION
  Works in Windows PowerShell and PowerShell 7 on Linux/WSL. The endpoint
  check uses Invoke-RestMethod rather than curl, so no bash assumptions are
  needed. -Mock never contacts the Ollama daemon.

.EXAMPLE
  ./scripts/run_ollama.ps1 -Action check

.EXAMPLE
  ./scripts/run_ollama.ps1 -Action serve

.EXAMPLE
  ./scripts/run_ollama.ps1 -Action generate -Count 50 -Out data/raw/cli_helper.jsonl

.EXAMPLE
  ./scripts/run_ollama.ps1 -Action eval -TestData runs/full/test.jsonl

.EXAMPLE
  ./scripts/run_ollama.ps1 -Action generate -Mock -Out data/raw/mock.jsonl
#>
[CmdletBinding()]
param(
    [ValidateSet('check', 'serve', 'generate', 'eval')]
    [string]$Action = 'check',
    [string]$Model = 'qwen3.8:27b',
    [string]$Endpoint = 'http://localhost:11434',
    [int]$NumCtx = 2048,
    [int]$Count = 20,
    [string]$TaskConfig = 'configs/tasks/cli_helper.yaml',
    [string]$Out = 'data/raw/cli_helper.jsonl',
    [string]$TestData = '',
    [switch]$Mock,
    [switch]$StartService,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$script:ModelAvailable = $false

function Test-OllamaEndpoint {
    try {
        $tags = Invoke-RestMethod -Uri "$Endpoint/api/tags" -TimeoutSec 3
    }
    catch {
        return $false
    }
    $models = @($tags.models | ForEach-Object { $_.name })
    $script:ModelAvailable = [bool](
        $models | Where-Object { $_ -eq $Model -or $_ -like "$Model*" }
    )
    return $true
}

function Start-OllamaIfNeeded {
    $reachable = Test-OllamaEndpoint
    if (-not $reachable -and $StartService) {
        $command = Get-Command ollama -ErrorAction SilentlyContinue
        if (-not $command) {
            throw 'ollama is not installed or not on PATH'
        }
        Write-Host "starting ollama serve at $Endpoint ..."
        $startArgs = @{ FilePath = 'ollama'; ArgumentList = 'serve' }
        if ($env:OS -eq 'Windows_NT') {
            $startArgs['WindowStyle'] = 'Hidden'
        }
        Start-Process @startArgs | Out-Null
        for ($attempt = 0; $attempt -lt 20 -and -not $reachable; $attempt++) {
            Start-Sleep -Seconds 1
            $reachable = Test-OllamaEndpoint
        }
    }
    if (-not $reachable) {
        throw "Ollama is not reachable at $Endpoint. Run 'ollama serve' (or pass -StartService)."
    }
    if (-not $script:ModelAvailable) {
        Write-Host "pulling $Model ..."
        & ollama pull $Model
        if ($LASTEXITCODE -ne 0) {
            throw "ollama pull $Model failed"
        }
        Test-OllamaEndpoint | Out-Null
    }
    Write-Host "Ollama ready: $Endpoint, model $Model"
}

function Invoke-Python {
    param([string[]]$Arguments)
    Push-Location $RepoRoot
    try {
        & python @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "python exited with code $LASTEXITCODE"
        }
    }
    finally {
        Pop-Location
    }
}

switch ($Action) {
    'check' {
        if ($Mock) {
            Write-Host 'mock mode: skipping Ollama reachability check'
            exit 0
        }
        if (-not (Test-OllamaEndpoint)) {
            Write-Host "Ollama is not reachable at $Endpoint"
            exit 1
        }
        if (-not $script:ModelAvailable) {
            Write-Host "Ollama is up at $Endpoint but $Model is not pulled"
            exit 1
        }
        Write-Host "OK: Ollama at $Endpoint has $Model"
        exit 0
    }
    'serve' {
        Start-OllamaIfNeeded
        exit 0
    }
    'generate' {
        if (-not $Mock) {
            Start-OllamaIfNeeded
        }
        $pythonArgs = @(
            'scripts/generate_data.py',
            '--task-config', $TaskConfig,
            '--out', $Out,
            '--count', "$Count",
            '--num-ctx', "$NumCtx"
        )
        if ($Mock) {
            $pythonArgs += '--mock'
        }
        else {
            $pythonArgs += @('--endpoint', "$Endpoint/v1", '--model', $Model)
        }
        if ($ExtraArgs) {
            $pythonArgs += $ExtraArgs
        }
        Invoke-Python $pythonArgs
        exit 0
    }
    'eval' {
        if (-not $Mock) {
            Start-OllamaIfNeeded
        }
        if (-not $Mock -and -not $TestData) {
            throw '-TestData is required for eval unless -Mock is used'
        }
        $pythonArgs = @('scripts/eval_model.py', '--task-config', $TaskConfig)
        if ($TestData) {
            $pythonArgs += @('--test-data', $TestData)
        }
        if ($Mock) {
            $pythonArgs += '--mock'
        }
        else {
            $pythonArgs += @('--endpoint', $Endpoint, '--student-model', $Model)
        }
        if ($ExtraArgs) {
            $pythonArgs += $ExtraArgs
        }
        Invoke-Python $pythonArgs
        exit 0
    }
}
