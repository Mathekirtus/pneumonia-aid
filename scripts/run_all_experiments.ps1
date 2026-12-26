<#
.SYNOPSIS
  Run all Pneumonia-Aid controlled experiments (4 main groups x 3 seeds + Opt-A ablation),
  latency benchmarks, and Val summary aggregation (plan v1.1 §4.1 & §7.2).

.DESCRIPTION
  Idempotent by default: skips any (exp_id, seed) that already has a finished non-smoke run
  with `metrics_val.json` under `outputs/runs/`. Pass -Seed42Only to run only first-round seed 42.
#>
param(
    [switch]$Seed42Only,
    [switch]$SkipOptA,
    [switch]$Force
)

$ErrorActionPreference = 'Continue'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$py = 'E:\conda\envs\pneumonia_proj\python.exe'
$env:TORCH_HOME = 'E:\cache\torch'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

$mainConfigs = @(
    @{ Id = 'exp1'; Path = 'configs/exp1_cnn_baseline.yaml' },
    @{ Id = 'exp2'; Path = 'configs/exp2_cnn_aug_wce.yaml' },
    @{ Id = 'exp3'; Path = 'configs/exp3_resnet18_ft.yaml' },
    @{ Id = 'exp4'; Path = 'configs/exp4_mobilenetv2_ft.yaml' }
)
$optAConfigs = @(
    @{ Id = 'opt_a1'; Path = 'configs/opt_a1_cnn_aug_only.yaml' },
    @{ Id = 'opt_a2'; Path = 'configs/opt_a2_cnn_wce_only.yaml' }
)

$seeds = if ($Seed42Only) { @(42) } else { @(42, 2026, 7) }
$jobs = New-Object System.Collections.Generic.List[object]

foreach ($s in $seeds) {
    foreach ($c in $mainConfigs) {
        $jobs.Add(@{ Id = $c.Id; Path = $c.Path; Seed = $s })
    }
}
if (-not $Seed42Only -and -not $SkipOptA) {
    foreach ($c in $optAConfigs) {
        $jobs.Add(@{ Id = $c.Id; Path = $c.Path; Seed = 42 })
    }
}

function Test-RunCompleted([string]$expId, [int]$seed) {
    $pattern = "${expId}_*_s${seed}_*"
    $dirs = Get-ChildItem -Path 'outputs/runs' -Directory -Filter $pattern -ErrorAction SilentlyContinue |
        Where-Object { -not $_.Name.StartsWith('smoke_') }
    foreach ($d in $dirs) {
        if ((Test-Path (Join-Path $d.FullName 'best.pt')) -and (Test-Path (Join-Path $d.FullName 'metrics_val.json'))) {
            return $d.Name
        }
    }
    return $null
}

$logFile = Join-Path $repoRoot 'outputs\runs\batch_run.log'
New-Item -ItemType Directory -Force (Split-Path -Parent $logFile) | Out-Null

$swAll = [System.Diagnostics.Stopwatch]::StartNew()
$failed = @()

Write-Output "=== Pneumonia-Aid Batch Runner: $($jobs.Count) jobs scheduled ==="
for ($i = 0; $i -lt $jobs.Count; $i++) {
    $job = $jobs[$i]
    $idx = $i + 1
    $existing = Test-RunCompleted -expId $job.Id -seed $job.Seed
    if ($existing -and -not $Force) {
        $msg = "[$idx/$($jobs.Count)] SKIP $($job.Id) seed=$($job.Seed) (already completed: $existing)"
        Write-Output $msg
        Add-Content -Path $logFile -Value "$(Get-Date -Format 's') | $msg"
        continue
    }

    $msg = "[$idx/$($jobs.Count)] START $($job.Id) seed=$($job.Seed) ($($job.Path))"
    Write-Output "`n$msg"
    Add-Content -Path $logFile -Value "$(Get-Date -Format 's') | $msg"

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $py -m pneumo.training.train --config $job.Path --seed $job.Seed
    $code = $LASTEXITCODE
    $sw.Stop()

    if ($code -ne 0) {
        $errMsg = "[$idx/$($jobs.Count)] FAIL $($job.Id) seed=$($job.Seed) exit=$code elapsed=$([math]::Round($sw.Elapsed.TotalMinutes,2))m"
        Write-Warning $errMsg
        Add-Content -Path $logFile -Value "$(Get-Date -Format 's') | $errMsg"
        $failed += "$($job.Id)_s$($job.Seed)"
    } else {
        $okMsg = "[$idx/$($jobs.Count)] DONE $($job.Id) seed=$($job.Seed) elapsed=$([math]::Round($sw.Elapsed.TotalMinutes,2))m"
        Write-Output $okMsg
        Add-Content -Path $logFile -Value "$(Get-Date -Format 's') | $okMsg"
    }
}

Write-Output "`n=== Running Latency Benchmarks ==="
& $py -m pneumo.evaluation.latency --runs-dir outputs/runs
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Latency benchmark exited with code $LASTEXITCODE"
    $failed += "latency_benchmark"
}

Write-Output "`n=== Summarizing Val Metrics (isolated from frozen outputs/summary) ==="
& $py -m pneumo.evaluation.summarize --out-dir outputs/summary_dev
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Val summary exited with code $LASTEXITCODE"
    $failed += "summarize_dev"
}

$swAll.Stop()
Write-Output "`n=== Batch Finished in $([math]::Round($swAll.Elapsed.TotalMinutes,2)) min | Failures: $($failed.Count) ==="
if ($failed.Count -gt 0) {
    Write-Warning ("Failed runs: " + ($failed -join ', '))
    exit 1
}
exit 0
