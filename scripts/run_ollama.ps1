#Requires -Version 5.1
<#
.SYNOPSIS
  Run the Weightless local workflow from PowerShell, checking Ollama first.

.DESCRIPTION
  Actions: check, serve, generate, filter, train, export, eval, bench and
  pipeline. Works in Windows PowerShell and PowerShell 7 on Linux/WSL.
  Endpoint checks use Invoke-RestMethod, not curl, so no bash assumptions are
  needed. -Mock never contacts the Ollama daemon and maps to each script's
  offline path (--mock, or --dry-run for train/export).

.EXAMPLE
  ./scripts/run_ollama.ps1 -Action check

.EXAMPLE
  ./scripts/run_ollama.ps1 -Action serve

.EXAMPLE
  ./scripts/run_ollama.ps1 -Action generate -Count 50 -Out data/raw/cli_helper.jsonl

.EXAMPLE
  ./scripts/run_ollama.ps1 -Action filter -Raw data/raw/cli_helper.jsonl

.EXAMPLE
  ./scripts/run_ollama.ps1 -Action pipeline -Mock -WorkDir runs/smoke -ReportDir artifacts/benchmarks
#>
[CmdletBinding()]
param(
    [ValidateSet(
        'check', 'serve', 'generate', 'filter', 'train', 'export', 'eval', 'bench', 'pipeline'
    )]
    [string]$Action = 'check',
    [string]$Model = 'qwen3.8:27b',
    [string]$Endpoint = 'http://localhost:11434',
    [int]$NumCtx = 2048,
    [int]$Count = 20,
    [string]$TaskConfig = 'configs/tasks/cli_helper.yaml',
    [string]$Out = 'data/raw/cli_helper.jsonl',
    [string]$Raw = 'data/raw/cli_helper.jsonl',
    [string]$Clean = 'data/clean/cli_helper.jsonl',
    [string]$Rejected = 'data/rejected/cli_helper.jsonl',
    [string]$TrainData = 'data/dataset/train.jsonl',
    [string]$ValData = 'data/dataset/val.jsonl',
    [string]$OutputDir = 'runs/student',
    [string]$ArtifactDir = 'artifacts/student-q4_k_m',
    [string]$ModelPath = '',
    [string]$TestData = '',
    [string]$QuantType = 'q4_k_m',
    [string]$BaseModel = '',
    [string]$WorkDir = '',
    [string]$ReportDir = '',
    [switch]$Execute,
    [switch]$Smoke,
    [switch]$Mock,
    [switch]$StartService,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$script:ModelAvailable = $false
$script:ModelSizeBytes = $null
$script:EffectiveNumCtx = $NumCtx

function Get-OllamaRoot {
    return ($Endpoint -replace '/v1/?$', '' -replace '/api/(chat|generate)/?$', '')
}

function Test-OllamaEndpoint {
    $root = Get-OllamaRoot
    try {
        $tags = Invoke-RestMethod -Uri "$root/api/tags" -TimeoutSec 3
    }
    catch {
        return $false
    }
    $entry = $tags.models |
        Where-Object { $_.name -eq $Model -or $_.name -like "$Model*" } |
        Select-Object -First 1
    $script:ModelAvailable = [bool]$entry
    if ($entry -and $entry.size) {
        $script:ModelSizeBytes = [int64]$entry.size
    }
    return $true
}

function Get-AvailableMemoryBytes {
    if ($env:OS -eq 'Windows_NT') {
        try {
            $os = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
            return [int64]$os.FreePhysicalMemory * 1KB
        }
        catch {
            return $null
        }
    }
    if (Test-Path '/proc/meminfo') {
        $line = Select-String -Path '/proc/meminfo' -Pattern '^MemAvailable:' |
            Select-Object -First 1
        if ($line) {
            return [int64](($line.Line -split '\s+')[1]) * 1KB
        }
    }
    return $null
}

function Get-ModelContextLimit {
    $root = Get-OllamaRoot
    try {
        $body = @{ name = $Model } | ConvertTo-Json
        $show = Invoke-RestMethod -Uri "$root/api/show" -Method Post `
            -Body $body -ContentType 'application/json' -TimeoutSec 5
    }
    catch {
        return $null
    }
    $property = $show.model_info.PSObject.Properties |
        Where-Object { $_.Name -like '*context_length' } |
        Select-Object -First 1
    if ($property) {
        return [int]$property.Value
    }
    return $null
}

function Show-ResourceHints {
    $script:EffectiveNumCtx = $NumCtx
    $limit = Get-ModelContextLimit
    if ($limit -and $NumCtx -gt $limit) {
        Write-Warning "num_ctx $NumCtx exceeds the model's $limit-token context; using $limit."
        $script:EffectiveNumCtx = $limit
    }
    $available = Get-AvailableMemoryBytes
    if ($available -and $script:ModelSizeBytes -and $available -lt $script:ModelSizeBytes) {
        $free = [math]::Round($available / 1GB, 1)
        $needed = [math]::Round($script:ModelSizeBytes / 1GB, 1)
        Write-Warning "only $free GB RAM available; $Model weights are $needed GB before context."
    }
}

function Start-OllamaIfNeeded {
    param([switch]$Force)
    $reachable = Test-OllamaEndpoint
    if (-not $reachable -and ($StartService -or $Force)) {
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
    Show-ResourceHints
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
        Show-ResourceHints
        Write-Host "OK: Ollama at $Endpoint has $Model"
        exit 0
    }
    'serve' {
        Start-OllamaIfNeeded -Force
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
            '--num-ctx', "$script:EffectiveNumCtx"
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
    'filter' {
        $pythonArgs = @(
            'scripts/filter_data.py',
            '--in', $Raw,
            '--out', $Clean,
            '--rejected', $Rejected,
            '--task-config', $TaskConfig
        )
        if ($ExtraArgs) {
            $pythonArgs += $ExtraArgs
        }
        Invoke-Python $pythonArgs
        exit 0
    }
    'train' {
        $pythonArgs = @(
            'scripts/train_student.py',
            '--train-data', $TrainData,
            '--val-data', $ValData,
            '--output-dir', $OutputDir,
            '--task-config', $TaskConfig
        )
        if ($BaseModel) {
            $pythonArgs += @('--base-model', $BaseModel)
        }
        if ($Mock) {
            $pythonArgs += '--dry-run'
        }
        if ($ExtraArgs) {
            $pythonArgs += $ExtraArgs
        }
        Invoke-Python $pythonArgs
        exit 0
    }
    'export' {
        $pythonArgs = @(
            'scripts/export_quant.py',
            '--checkpoint', $OutputDir,
            '--out-dir', $ArtifactDir,
            '--quant-type', $QuantType
        )
        if ($BaseModel) {
            $pythonArgs += @('--base-model', $BaseModel)
        }
        if ($Mock) {
            $pythonArgs += '--dry-run'
        }
        elseif ($Execute) {
            $pythonArgs += '--execute'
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
    'bench' {
        if (-not $ModelPath) {
            throw '-ModelPath is required for bench'
        }
        if (-not $TestData) {
            throw '-TestData is required for bench'
        }
        $pythonArgs = @(
            'scripts/bench_targets.py',
            '--model-path', $ModelPath,
            '--test-data', $TestData,
            '--task-config', $TaskConfig
        )
        if ($Mock) {
            $pythonArgs += '--mock'
        }
        else {
            $pythonArgs += @('--endpoint', $Endpoint)
        }
        if ($ExtraArgs) {
            $pythonArgs += $ExtraArgs
        }
        Invoke-Python $pythonArgs
        exit 0
    }
    'pipeline' {
        if (-not $Mock -and -not $Smoke) {
            Start-OllamaIfNeeded
        }
        $pythonArgs = @(
            'scripts/run_pipeline.py',
            '--count', "$Count",
            '--task-config', $TaskConfig,
            '--quant-type', $QuantType
        )
        if ($WorkDir) {
            $pythonArgs += @('--work-dir', $WorkDir)
        }
        if ($Mock) {
            $pythonArgs += '--mock'
        }
        if ($Smoke) {
            $pythonArgs += '--smoke'
        }
        if ($ReportDir) {
            $pythonArgs += @('--report-dir', $ReportDir)
        }
        if ($ExtraArgs) {
            $pythonArgs += $ExtraArgs
        }
        Invoke-Python $pythonArgs
        exit 0
    }
}
