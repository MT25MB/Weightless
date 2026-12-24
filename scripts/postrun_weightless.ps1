<#
.SYNOPSIS
Post-run verification for the Weightless benchmark tracks (PowerShell 5.1).

.DESCRIPTION
After a Track A, B or C run this checks D: storage isolation, the weight
exclusions, the pending/unmeasured ledger rows, optionally syncs the site
payload from explicit reports, refreshes the release manifest and runs the
three offline gates. It never commits: it prints git status for review.

.PARAMETER Track
Which track just ran: A, B, C or all. Only labels the summary.

.PARAMETER StrictPendingCheck
Fail when a pending/unmeasured row disappears from the ledger, not just when
one gains a metric.

.PARAMETER BenchmarkReport
A bench_targets report to sync explicitly. Without it and -EvalReport no sync
runs (a bare sync_site.py would overwrite the measured payload with samples).

.PARAMETER EvalReport
An eval_model report to sync explicitly, used together with -BenchmarkReport.

.PARAMETER RepoRoot
The Weightless checkout. Defaults to the parent of this script's folder.

.PARAMETER WeightlessHome
The heavy artifact store checked for isolation. Defaults to D:\Weightless\v0.1.0.

.PARAMETER OllamaModelsDir
The Ollama model store checked for isolation. Defaults to D:\OllamaModels.

.PARAMETER SkipCommands
Skip sync/manifest/gates; used by offline smoke tests.

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\postrun_weightless.ps1 -Track all
#>
[CmdletBinding()]
param(
    [ValidateSet('A', 'B', 'C', 'all')]
    [string]$Track = 'all',
    [switch]$StrictPendingCheck,
    [string]$BenchmarkReport = '',
    [string]$EvalReport = '',
    [string]$RepoRoot = '',
    [string]$WeightlessHome = 'D:\Weightless\v0.1.0',
    [string]$OllamaModelsDir = 'D:\OllamaModels',
    [switch]$SkipCommands
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrEmpty($RepoRoot)) {
    # $PSScriptRoot is not populated while PS 5.1 evaluates parameter defaults.
    $RepoRoot = Split-Path -Parent $PSScriptRoot
}
$LedgerPath = Join-Path $RepoRoot 'docs/data/benchmarks.json'
$ManifestDir = Join-Path $WeightlessHome 'reports'
$ManifestPath = Join-Path $ManifestDir 'release-manifest.json'
$ArtifactDir = Join-Path $WeightlessHome 'artifacts/student-multi-v6'
$script:problems = 0

function Write-Check {
    param([string]$Name, [bool]$Ok, [string]$Detail)
    if ($Ok) {
        Write-Host ("PASS  {0,-30} {1}" -f $Name, $Detail)
    }
    else {
        Write-Host ("FAIL  {0,-30} {1}" -f $Name, $Detail) -ForegroundColor Red
        $script:problems++
    }
}

function Invoke-Native {
    param([string]$Label, [string]$Exe, [string[]]$Arguments)
    Write-Host ("==> {0}: {1} {2}" -f $Label, $Exe, ($Arguments -join ' '))
    & $Exe $Arguments 2>&1 | Select-Object -Last 2
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Host ("FAILED: {0} (exit {1})" -f $Label, $code) -ForegroundColor Red
        exit $code
    }
}

function Get-PendingSnapshot {
    param([string]$Path)
    $snapshot = @{}
    if (-not (Test-Path -LiteralPath $Path)) { return $snapshot }
    try {
        $ledger = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
    }
    catch {
        Write-Host ("ledger unreadable: {0}" -f $_.Exception.Message) -ForegroundColor Red
        $script:problems++
        return $snapshot
    }
    $skip = @('tier', 'name', 'quant', 'role', 'size_class', 'measured', 'description', 'gguf_files', 'peak_rss_measured', 'budgets')
    foreach ($collection in 'tiers', 'candidates') {
        foreach ($row in @($ledger.$collection)) {
            if ($null -eq $row) { continue }
            if ($row.measured -ne $false) { continue }
            $label = $row.tier
            if ([string]::IsNullOrEmpty($label)) { $label = $row.name }
            $withMetrics = 0
            foreach ($prop in $row.PSObject.Properties) {
                if ($skip -contains $prop.Name) { continue }
                if ($null -ne $prop.Value) { $withMetrics++ }
            }
            $snapshot[$label] = $withMetrics
        }
    }
    return $snapshot
}

function Get-ArtifactSummary {
    param([string]$Directory)
    $reports = @()
    if (Test-Path -LiteralPath $Directory) {
        $reports = @(Get-ChildItem -Path $Directory -Recurse -File -Filter *.json -ErrorAction SilentlyContinue)
    }
    $newest = $null
    if ($reports.Count -gt 0) {
        $newest = ($reports | Sort-Object LastWriteTime | Select-Object -Last 1).Name
    }
    return @{ Count = $reports.Count; Newest = $newest }
}

Write-Host ("Weightless post-run: track {0} in {1}" -f $Track, $RepoRoot)
$artifactsBefore = Get-ArtifactSummary (Join-Path $RepoRoot 'artifacts/benchmarks')
$pendingBefore = Get-PendingSnapshot $LedgerPath

# 1. Storage isolation.
Write-Check 'weightless home' (Test-Path -LiteralPath $WeightlessHome) $WeightlessHome
Write-Check 'ollama models dir' (Test-Path -LiteralPath $OllamaModelsDir) $OllamaModelsDir
$heavy = @(Get-ChildItem -Path $RepoRoot -Recurse -File -Include *.gguf, *.safetensors, *.bin, *.pt -ErrorAction SilentlyContinue)
Write-Check 'repo heavy files' ($heavy.Count -eq 0) ("{0} weight files in the checkout" -f $heavy.Count)

# 2. Weight exclusions in .gitignore.
foreach ($probe in '.gguf', '.safetensors', '.bin', '.pt') {
    $ignored = $false
    if (Get-Command git -ErrorAction SilentlyContinue) {
        & git -C $RepoRoot check-ignore -q ("weights/model" + $probe)
        $ignored = ($LASTEXITCODE -eq 0)
    }
    Write-Check ("gitignore " + $probe) $ignored ("weights/model" + $probe)
}

if (-not $SkipCommands) {
    # 3. Explicit sync only - a bare sync would overwrite measured data.
    if ((-not [string]::IsNullOrEmpty($BenchmarkReport)) -and (-not [string]::IsNullOrEmpty($EvalReport))) {
        Invoke-Native 'sync' 'python' @('scripts/sync_site.py', '--benchmark', $BenchmarkReport, '--eval', $EvalReport, '--out-dir', 'docs/data')
    }
    else {
        Write-Host 'NOTE  no -BenchmarkReport/-EvalReport given; skipping the sync (bare sync is forbidden)'
    }

    # 4. Manifest refresh.
    if (Test-Path -LiteralPath $ArtifactDir) {
        if (-not (Test-Path -LiteralPath $ManifestDir)) {
            New-Item -ItemType Directory -Path $ManifestDir | Out-Null
        }
        Invoke-Native 'manifest' 'python' @('scripts/build_release_manifest.py', '--artifact-dir', $ArtifactDir, '--benchmark-dir', 'artifacts/benchmarks', '--out', $ManifestPath)
    }
    else {
        Write-Host ("NOTE  artifact dir missing, manifest not refreshed: {0}" -f $ArtifactDir)
    }

    # 5. Offline gates.
    Invoke-Native 'gate pytest' 'python' @('-m', 'pytest', '-q')
    Invoke-Native 'gate sync check' 'python' @('scripts/sync_site.py', '--check')
    Invoke-Native 'gate quality' 'python' @('scripts/check_quality.py')
}
else {
    Write-Host 'SKIP  sync, manifest and gates (-SkipCommands)'
}

# 6. Pending/unmeasured preservation.
$artifactsAfter = Get-ArtifactSummary (Join-Path $RepoRoot 'artifacts/benchmarks')
$pendingAfter = Get-PendingSnapshot $LedgerPath
Write-Host ("pending rows before: {0} | after: {1}" -f $pendingBefore.Count, $pendingAfter.Count)
foreach ($name in $pendingBefore.Keys) {
    if (-not $pendingAfter.ContainsKey($name)) {
        if ($StrictPendingCheck) {
            Write-Check ("pending kept: " + $name) $false 'row disappeared from the ledger'
        }
        else {
            Write-Host ("WARN  pending row disappeared: {0}" -f $name) -ForegroundColor Yellow
        }
        continue
    }
    Write-Check ("pending nulls: " + $name) ($pendingAfter[$name] -eq 0) ("{0} metric field(s) present" -f $pendingAfter[$name])
}
Write-Host ("artifacts before: {0} report(s), newest {1}" -f $artifactsBefore.Count, $artifactsBefore.Newest)
Write-Host ("artifacts after:  {0} report(s), newest {1}" -f $artifactsAfter.Count, $artifactsAfter.Newest)

# 7. Human review - never commit automatically.
Write-Host '--- git status ---'
& git -C $RepoRoot status --short

if ($script:problems -gt 0) {
    Write-Host ("post-run failed: {0} problem(s)" -f $script:problems) -ForegroundColor Red
    exit 1
}
Write-Host 'post-run passed'
exit 0
