# Asterix-Bot

Deep Q-learning agents for the MinAtar Asterix environment. The project compares a spatial CNN with agents that use structured, hand-engineered facts.

## TA quick start

From the repository root in PowerShell, create an environment and install dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the focused checks:

```powershell
python scripts/test_observations.py
python scripts/test_models.py
python scripts/test_dqn.py
```

Train one agent and seed (available agents: `fact`, `fact_v3`, `spatial`, and `flat`):

```powershell
python -m src.train --agent spatial --steps 500000 --seed 42
```

Training writes evaluation logs and checkpoints under `results/` and `checkpoints/`. Summarize completed runs and generate plots with:

```powershell
python scripts/summarize_results.py --steps 500000 --agents fact spatial
python scripts/plot_final_results.py
```

The plot script writes PNG and PDF figures to `results/figures/`; it needs complete evaluation logs for all five seeds of a configuration. To summarize V3 runs, use `--steps 750000 --agents fact_v3`. Optional held-out V3 evaluation is `python scripts/final_evaluation.py --configuration fact_v3` and requires final checkpoints for seeds 42–46.

On BU SCC, submit `qsub scripts/run_fact_experiments.sh`. It expects the Python module and virtual-environment path configured in that script.
