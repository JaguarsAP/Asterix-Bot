import argparse
import csv
from pathlib import Path

import numpy as np

from src.models.fact_model import FactDQN
from src.models.flat_model import FlatDQN
from src.models.image_model import ImageDQN


MODEL_ARCHITECTURES = [
    ("FactDQN (fact_v3)", FactDQN),
    ("ImageDQN (spatial)", ImageDQN),
    ("FlatDQN (flat)", FlatDQN),
]


def print_parameter_comparison():

    print("\n=== CURRENT MODEL PARAMETER COMPARISON ===")
    print(f"{'Model':<22} {'Trainable parameters':>22}")

    for model_name, model_class in MODEL_ARCHITECTURES:
        model = model_class()
        parameter_count = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        print(f"{model_name:<22} {parameter_count:>22,}")


def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500000)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44, 45, 46],
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        default=["fact", "spatial", "flat"],
    )
    return parser.parse_args()


def main():

    args = parse_args()
    summaries = []

    print_parameter_comparison()

    for agent in args.agents:

        print(f"\n=== {agent.upper()} AGENT ===")

        agent_results = []

        for seed in args.seeds:

            path = Path(
                f"results/{agent}_seed{seed}"
                f"_steps{args.steps}_evaluation.csv"
            )

            if not path.exists():
                print(f"Missing experiment: {path}")
                continue

            with open(path, newline="") as file:
                rows = list(csv.DictReader(file))

            if not rows or int(rows[-1]["step"]) != args.steps:
                print(f"Incomplete experiment: {path}")
                continue

            best = max(
                rows,
                key=lambda row: float(row["mean_reward"])
            )

            final = rows[-1]

            summary = {
                "agent": agent,
                "seed": seed,
                "best_reward": float(best["mean_reward"]),
                "best_step": int(best["step"]),
                "final_reward": float(final["mean_reward"]),
                "final_median": float(final["median_reward"]),
                "final_mean_length": float(final["mean_length"]),
                "max_reward": max(
                    float(row["max_reward"]) for row in rows
                ),
                "runtime_seconds": float(final["elapsed_seconds"]),
                "steps_per_second": (
                    args.steps / float(final["elapsed_seconds"])
                ),
                "mean_checkpoint_reward": np.mean([
                    float(row["mean_reward"]) for row in rows
                ])
            }

            summaries.append(summary)
            agent_results.append(summary)

            print(
                f"Seed {seed} | "
                f"Best: {summary['best_reward']:.3f} | "
                f"Final: {summary['final_reward']:.3f} | "
                f"Runtime: {summary['runtime_seconds']:.1f}s"
            )

        if not agent_results:
            continue

        print("\nAggregate results:")
        print("Completed runs:", len(agent_results))

        metrics = [
            "best_reward",
            "final_reward",
            "final_median",
            "final_mean_length",
            "max_reward",
            "runtime_seconds",
            "steps_per_second",
            "mean_checkpoint_reward"
        ]

        for metric in metrics:

            values = [
                result[metric] for result in agent_results
            ]

            mean = np.mean(values)

            std = (
                np.std(values, ddof=1)
                if len(values) > 1
                else float("nan")
            )

            print(
                f"{metric}: {mean:.3f} +/- {std:.3f}"
            )

    if summaries:

        output_path = Path(
            f"results/experiment_summary_{args.steps}.csv"
        )

        with open(output_path, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(summaries[0].keys())
            )

            writer.writeheader()
            writer.writerows(summaries)

        print(f"\nSummary saved to {output_path}")


if __name__ == "__main__":
    main()