$ErrorActionPreference = "Stop"

Set-Location (Split-Path -Parent $PSScriptRoot)

$seeds = @(42, 43, 44, 45, 46)
$steps = 750000

New-Item -ItemType Directory -Force -Path results/logs | Out-Null

foreach ($seed in $seeds) {

    Write-Host ""
    Write-Host "========================================"
    Write-Host "Training fact_v3 | Seed $seed"
    Write-Host "========================================"

    $log = "results/logs/fact_v3_seed${seed}_steps${steps}.log"

    py -3.13 -u -m src.train `
        --agent fact_v3 `
        --steps $steps `
        --seed $seed `
        --eval-frequency 50000 `
        --eval-episodes 100 |
        Tee-Object -FilePath $log

    if ($LASTEXITCODE -ne 0) {
        throw "Training failed: fact_v3 seed $seed"
    }

    Write-Host "Completed fact_v3 with seed $seed"
}

py -3.13 scripts/summarize_results.py `
    --steps $steps `
    --agents fact_v3

if ($LASTEXITCODE -ne 0) {
    throw "Failed to summarize fact_v3 results"
}

Write-Host ""
Write-Host "ALL FACT V3 EXPERIMENTS COMPLETE"
