<#
.SYNOPSIS
Opt-in wrapper for the distillation gates (PowerShell 5.1).

.DESCRIPTION
Runs the same fixture-backed checks as the "Distillation dry run and dataset
audit" step in .github/workflows/offline-gates.yml, sequentially and stopping
at the first failure:
  1. build_distill_pairs.py --dry-run against the failed-eval fixture
  2. audit_distill_dataset.py against the clean pairs fixture
  3. audit_distill_dataset.py against the truncated fixture, requiring the
     num_ctx: 2048 truncation guard to fire

It is NEVER auto-loaded by $PROFILE and never mutates .git/hooks. It is
strictly read-only: artifacts/benchmarks/ and docs/data/benchmarks.js are not
written, so pending/unmeasured rows (including tier1_constrained_cpu and
tier2_extreme_edge) are preserved.

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\invoke_distill_gates.ps1
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = ''
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrEmpty($RepoRoot)) {
    $RepoRoot = Split-Path -Parent $PSScriptRoot
}

$FailedEval = 'tests\fixtures\distill\failed_eval.json'
$CleanPairs = 'tests\fixtures\distill\clean_pairs.jsonl'
$TruncatedPairs = 'tests\fixtures\distill\truncated_pairs.jsonl'

function Invoke-Gate {
    param([string]$Name, [string[]]$Arguments)
    Write-Host ("==> {0}: python {1}" -f $Name, ($Arguments -join ' '))
    & python @Arguments
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Host ("FAIL  {0} (exit {1})" -f $Name, $code) -ForegroundColor Red
        exit $code
    }
    Write-Host ("PASS  {0}" -f $Name) -ForegroundColor Green
}

Push-Location $RepoRoot
try {
    foreach ($path in $FailedEval, $CleanPairs, $TruncatedPairs) {
        if (-not (Test-Path -LiteralPath $path)) {
            Write-Host ("FAIL  fixture missing: {0}" -f $path) -ForegroundColor Red
            exit 1
        }
    }
    Invoke-Gate 'distill dry run' @('scripts\build_distill_pairs.py', '--dry-run', '--report', $FailedEval)
    Invoke-Gate 'dataset audit (clean)' @('scripts\audit_distill_dataset.py', '--data', $CleanPairs)

    $output = & python scripts\audit_distill_dataset.py --data $TruncatedPairs
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Host ("FAIL  dataset audit (truncated) (exit {0})" -f $code) -ForegroundColor Red
        exit $code
    }
    if (-not ($output | Select-String -Pattern 'truncation_flags: 1' -Quiet)) {
        Write-Host 'FAIL  the num_ctx truncation guard did not fire' -ForegroundColor Red
        exit 1
    }
    Write-Host 'PASS  dataset audit (truncated): truncation guard fired' -ForegroundColor Green
    Write-Host 'distill gates passed' -ForegroundColor Green
    exit 0
}
finally {
    Pop-Location
}
