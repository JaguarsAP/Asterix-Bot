#!/bin/bash -l
#$ -cwd
#$ -N fact-v3
#$ -l h_rt=04:00:00
#$ -j y

set -euo pipefail
module load python3/3.13.8
source "$HOME/venvs/asterix-bot/bin/activate"

mkdir -p results/logs
for seed in 42 43 44 45 46; do
  python -u -m src.train \
    --agent fact_v3 --steps 750000 --seed "$seed" \
    --eval-frequency 50000 --eval-episodes 100 \
    2>&1 | tee "results/logs/fact_v3_seed${seed}_steps750000.log"
done

python scripts/summarize_results.py --steps 750000 --agents fact_v3