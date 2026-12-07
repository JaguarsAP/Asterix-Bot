import csv
import subprocess
import types
from pathlib import Path

import numpy as np
import torch

from src.evaluate import evaluate_agent
from src.models.flat_model import FlatDQN
from src.observations import flat_observation


SEEDS = range(42, 47)
EVAL_SEED = 20000
EVAL_EPISODES = 100
STEPS = 500000
DEVICE = "cpu"

ROOT = Path(__file__).resolve().parents[1]

###THis code was Ai generated
def load_historical_module(commit, file_path):

    source = subprocess.check_output(
        ["git", "show", f"{commit}:{file_path}"],
        cwd=ROOT,
        text=True
    )

    module = types.ModuleType(
        f"{commit}_{Path(file_path).stem}"
    )

    exec(compile(source, file_path, "exec"), module.__dict__)

    return module


def get_configurations():

    configurations = []

    for version, commit in [
        ("v1", "2ebdeed"),
        ("v2", "05725e6")
    ]:

        observations = load_historical_module(
            commit, "src/observations.py"
        )

        fact_module = load_historical_module(
            commit, "src/models/fact_model.py"
        )

        image_module = load_historical_module(
            commit, "src/models/image_model.py"
        )

        checkpoint_dir = (
            ROOT / "archives" / version / "checkpoints"
        )

        configurations.extend([
            {
                "name": f"fact_{version}",
                "agent": "fact",
                "model": fact_module.FactDQN,
                "observation": observations.fact_observation,
                "directory": checkpoint_dir
            },
            {
                "name": f"spatial_{version}",
                "agent": "spatial",
                "model": image_module.ImageDQN,
                "observation": observations.spatial_observation,
                "directory": checkpoint_dir
            }
        ])

    configurations.append({
        "name": "flat",
        "agent": "flat",
        "model": FlatDQN,
        "observation": flat_observation,
        "directory": ROOT / "checkpoints"
    })

    return configurations


def main():

    torch.set_num_threads(1)

    configurations = get_configurations()
    rows = []

    output_path = ROOT / "results" / "final_evaluation.csv"

    # Verify all checkpoints before beginning.
    for config in configurations:
        for seed in SEEDS:

            path = config["directory"] / (
                f"{config['agent']}_seed{seed}"
                f"_steps{STEPS}_final.pt"
            )

            if not path.exists():
                raise FileNotFoundError(path)

    print("All 25 checkpoints found.")

    for config in configurations:

        print(f"\n=== {config['name'].upper()} ===")

        for seed in SEEDS:

            checkpoint_path = config["directory"] / (
                f"{config['agent']}_seed{seed}"
                f"_steps{STEPS}_final.pt"
            )

            checkpoint = torch.load(
                checkpoint_path,
                map_location=DEVICE,
                weights_only=True
            )

            model = config["model"](5).to(DEVICE)

            model.load_state_dict(
                checkpoint["model_state_dict"],
                strict=True
            )

            model.eval()

            metrics = evaluate_agent(
                model=model,
                observation_function=config["observation"],
                num_episodes=EVAL_EPISODES,
                seed=EVAL_SEED,
                device=DEVICE
            )

            row = {
                "configuration": config["name"],
                "training_seed": seed,
                "evaluation_seed": EVAL_SEED,
                "evaluation_episodes": EVAL_EPISODES,
                "parameters": sum(
                    p.numel() for p in model.parameters()
                ),
                **metrics
            }

            rows.append(row)

            print(
                f"Seed {seed} | "
                f"Reward: {metrics['mean_reward']:.3f} | "
                f"Median: {metrics['median_reward']:.3f} | "
                f"Length: {metrics['mean_length']:.2f}",
                flush=True
            )

            # Save after every completed evaluation.
            with open(output_path, "w", newline="") as file:

                writer = csv.DictWriter(
                    file, fieldnames=rows[0].keys()
                )

                writer.writeheader()
                writer.writerows(rows)

    print("\n=== FINAL AGGREGATE RESULTS ===")

    for config in configurations:

        group = [
            row for row in rows
            if row["configuration"] == config["name"]
        ]

        rewards = [row["mean_reward"] for row in group]
        lengths = [row["mean_length"] for row in group]

        print(f"\n{config['name'].upper()}")

        print(
            f"Mean reward: {np.mean(rewards):.3f} "
            f"+/- {np.std(rewards, ddof=1):.3f}"
        )

        print(
            f"Mean episode length: {np.mean(lengths):.3f} "
            f"+/- {np.std(lengths, ddof=1):.3f}"
        )

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
