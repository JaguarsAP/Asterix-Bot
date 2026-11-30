$ErrorActionPreference = "Stop"

$seeds = @(43, 44, 45, 46)
$agents = @("fact", "spatial")
$steps = 500000

New-Item -ItemType Directory -Force -Path results/logs | Out-Null

foreach ($seed in $seeds) {

    foreach ($agent in $agents) {

        Write-Host ""
        Write-Host "========================================"
        Write-Host "Training $agent | Seed $seed"
        Write-Host "========================================"

        $log = "results/logs/${agent}_seed${seed}_steps${steps}.log"

        py -3.13 -u -m src.train `
            --agent $agent `
            --steps $steps `
            --seed $seed |
            Tee-Object -FilePath $log

        if ($LASTEXITCODE -ne 0) {
            throw "Training failed: $agent seed $seed"
        }

        Write-Host "Completed $agent with seed $seed"
    }
}

Write-Host ""
Write-Host "ALL TRAINING EXPERIMENTS COMPLETE"