<#
.SYNOPSIS
Preflight checks before the Weightless benchmark tracks (Tracks A, B, C).

.DESCRIPTION
Verifies D: storage isolation, the Ollama model store, git weight exclusions,
the teacher config, the pending/unmeasured ledger rows and - unless -SkipGates
is given - the three offline gates. Exits 0 only when every check passes.

.PARAMETER RepoRoot
The Weightless checkout. Defaults to the parent of this script's folder.

.PARAMETER OllamaModelsDir
Where Ollama keeps its blobs and manifests. Defaults to D:\OllamaModels.

.PARAMETER ExpectedTeacher
The teacher model id that configs/teacher.yaml must name.

.PARAMETER RequireOllamaRunning
Also require a reachable Ollama endpoint at http://localhost:11434.

.PARAMETER SkipGates
Skip the pytest / sync_site / check_quality gate execution (used by offline
smoke tests; the operator run keeps the gates on).

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\preflight_weightless.ps1
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = '',
    [string]$WeightlessHome = 'D:\Weightless\v0.1.0',
    [string]$OllamaModelsDir = 'D:\OllamaModels',
    [string]$ExpectedTeacher = 'qwen3.8:27b',
    [string]$OllamaEndpoint = 'http://localhost:11434',
    [switch]$RequireOllamaRunning,
    [switch]$SkipGates
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrEmpty($RepoRoot)) {
    # $PSScriptRoot is not populated while PS 5.1 evaluates parameter defaults.
    $RepoRoot = Split-Path -Parent $PSScriptRoot
}
$script:failures = 0

function Write-Check {
    param([string]$Name, [bool]$Ok, [string]$Detail)
    if ($Ok) {
        Write-Host ("PASS  {0,-30} {1}" -f $Name, $Detail)
    }
    else {
        Write-Host ("FAIL  {0,-30} {1}" -f $Name, $Detail) -ForegroundColor Red
        $script:failures++
    }
}

Write-Host ("Weightless preflight: {0}" -f $RepoRoot)

# 1. D: storage isolation - the stores exist and the checkout holds no weights.
Write-Check 'weightless home' (Test-Path -LiteralPath $WeightlessHome) $WeightlessHome
Write-Check 'ollama models dir' (Test-Path -LiteralPath $OllamaModelsDir) $OllamaModelsDir
$heavy = @(Get-ChildItem -Path $RepoRoot -Recurse -File -Include *.gguf, *.safetensors, *.bin, *.pt -ErrorAction SilentlyContinue)
Write-Check 'repo heavy files' ($heavy.Count -eq 0) ("{0} weight files in the checkout" -f $heavy.Count)

# 2. OLLAMA_MODELS alignment: a set variable must point at the D: store.
$modelsEnv = $env:OLLAMA_MODELS
if ([string]::IsNullOrEmpty($modelsEnv)) {
    Write-Check 'OLLAMA_MODELS' $true 'not set; Ollama uses its default store'
}
else {
    $same = ($modelsEnv.TrimEnd('\') -ieq $OllamaModelsDir.TrimEnd('\'))
    Write-Check 'OLLAMA_MODELS' $same ("{0} (expected {1})" -f $modelsEnv, $OllamaModelsDir)
}

# 3. Git weight exclusions.
foreach ($probe in '.gguf', '.safetensors', '.bin', '.pt') {
    $ignored = $false
    if (Get-Command git -ErrorAction SilentlyContinue) {
        & git -C $RepoRoot check-ignore -q ("weights/model" + $probe)
        $ignored = ($LASTEXITCODE -eq 0)
    }
    Write-Check ("gitignore " + $probe) $ignored ("weights/model" + $probe)
}

# 4. Teacher config.
$teacherPath = Join-Path $RepoRoot 'configs/teacher.yaml'
$teacherOk = $false
$teacherDetail = "missing $teacherPath"
if (Test-Path -LiteralPath $teacherPath) {
    $teacherText = Get-Content -LiteralPath $teacherPath -Raw
    $modelMatch = [regex]::Match($teacherText, '(?m)^model:\s*"?([^\s"]+)"?')
    $ctxMatch = [regex]::Match($teacherText, '(?m)^num_ctx:\s*(\d+)')
    $teacherModel = $modelMatch.Groups[1].Value
    $teacherCtx = $ctxMatch.Groups[1].Value
    $teacherOk = ($teacherModel -eq $ExpectedTeacher) -and ($teacherCtx -eq '2048')
    $teacherDetail = ("model={0} num_ctx={1}" -f $teacherModel, $teacherCtx)
}
Write-Check 'teacher config' $teacherOk $teacherDetail

# 5. Ledger: pending/unmeasured rows must still be present.
$ledgerPath = Join-Path $RepoRoot 'docs/data/benchmarks.json'
$pendingOk = $false
$pendingDetail = "missing $ledgerPath"
if (Test-Path -LiteralPath $ledgerPath) {
    try {
        $ledger = Get-Content -LiteralPath $ledgerPath -Raw | ConvertFrom-Json
        $pending = @($ledger.tiers | Where-Object { $_.measured -eq $false })
        $pendingOk = ($pending.Count -gt 0)
        $pendingDetail = ("{0} pending tier(s): {1}" -f $pending.Count, (($pending | ForEach-Object { $_.tier }) -join ', '))
    }
    catch {
        $pendingDetail = ("unreadable ledger: {0}" -f $_.Exception.Message)
    }
}
Write-Check 'pending/unmeasured rows' $pendingOk $pendingDetail

# 6. Optionally require the local Ollama endpoint to serve the teacher.
if ($RequireOllamaRunning) {
    $running = $false
    $served = $false
    $detail = $OllamaEndpoint
    try {
        $tags = Invoke-RestMethod -Uri ($OllamaEndpoint.TrimEnd('/') + '/api/tags') -TimeoutSec 3
        $running = $true
        $names = @($tags.models | ForEach-Object { $_.name })
        $served = @($names | Where-Object { $_ -eq $ExpectedTeacher -or $_ -eq ($ExpectedTeacher + ':latest') }).Count -gt 0
        if (-not $served) {
            $detail = ("{0} answers but does not list {1} (check OLLAMA_MODELS)" -f $OllamaEndpoint, $ExpectedTeacher)
        }
    }
    catch {
        $running = $false
    }
    Write-Check 'ollama running' $running $OllamaEndpoint
    Write-Check 'teacher served' $served $detail
}

# 7. Offline gates, run from the checkout.
if (-not $SkipGates) {
    Push-Location $RepoRoot
    try {
        $gates = @(
            @('pytest', 'python', @('-m', 'pytest', '-q')),
            @('sync check', 'python', @('scripts/sync_site.py', '--check')),
            @('quality', 'python', @('scripts/check_quality.py'))
        )
        foreach ($gate in $gates) {
            $name = $gate[0]
            $exe = $gate[1]
            $gateArgs = $gate[2]
            $tail = & $exe $gateArgs 2>&1 | Select-Object -Last 1
            $code = $LASTEXITCODE
            Write-Check ("gate " + $name) ($code -eq 0) ("exit {0}: {1}" -f $code, $tail)
        }
    }
    finally {
        Pop-Location
    }
}
else {
    Write-Host "SKIP  gates (--SkipGates)"
}

if ($script:failures -gt 0) {
    Write-Host ("preflight failed: {0} check(s)" -f $script:failures) -ForegroundColor Red
    exit 1
}
Write-Host 'preflight passed'
exit 0
