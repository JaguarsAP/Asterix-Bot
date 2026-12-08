from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

SEEDS = range(42, 47)
CONFIGS = {
    "fact_v1": ("Fact V1", "archives/v1/results", "fact", 500000),
    "fact_v2": ("Fact V2", "results", "fact", 500000),
    "fact_v3": ("Fact V3", "results", "fact_v3", 750000),
    "flat": ("Flat MLP", "results", "flat", 500000),
    "spatial_v1": ("Spatial V1", "archives/v1/results", "spatial", 500000),
    "spatial_v2": ("Spatial V2", "results", "spatial", 500000),
}

COLORS = {
    "fact_v1": "#D97706",
    "fact_v2": "#FBBF24",
    "fact_v3": "#B45309",
    "flat": "#16A34A",
    "spatial_v1": "#2563EB",
    "spatial_v2": "#60A5FA",
    "random": "#94A3B8",
}

# Trainable parameter counts for each version, using five action outputs.
PARAMETER_COUNTS = {
    "fact_v1": 41797,
    "fact_v2": 44677,
    "fact_v3": 80389,
    "flat": 59909,
    "spatial_v1": 42293,
    "spatial_v2": 23061,
}

plt.rcParams.update({
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "axes.axisbelow": True,
})


def save_figure(fig, name):

    fig.tight_layout()
    fig.savefig(OUTPUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}")


def evaluation_path(config, seed):

    _, directory, agent, steps = CONFIGS[config]
    return ROOT / directory / (
        f"{agent}_seed{seed}_steps{steps}_evaluation.csv"
    )


def available_configurations():

    return [
        config
        for config in CONFIGS
        if all(evaluation_path(config, seed).exists() for seed in SEEDS)
    ]


def load_evaluation_logs(config):

    frames = []
    for seed in SEEDS:
        df = pd.read_csv(evaluation_path(config, seed))
        df["training_seed"] = seed
        df["configuration"] = config
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def load_last_evaluations(configurations):

    rows = []
    for config in configurations:
        logs = load_evaluation_logs(config)
        for seed, group in logs.groupby("training_seed"):
            final = group.sort_values("step").iloc[-1]
            rows.append({
                "configuration": config,
                "training_seed": seed,
                "mean_reward": float(final["mean_reward"]),
                "mean_length": float(final["mean_length"]),
            })

    return pd.DataFrame(rows)


def load_training_summaries(configurations):

    rows = []
    for config in configurations:
        logs = load_evaluation_logs(config)
        for seed, group in logs.groupby("training_seed"):
            final = group.sort_values("step").iloc[-1]
            rows.append({
                "configuration": config,
                "training_seed": seed,
                "runtime_seconds": float(final["elapsed_seconds"]),
                "steps_per_second": (
                    float(final["step"]) / float(final["elapsed_seconds"])
                ),
                "best_reward": float(group["mean_reward"].max()),
                "final_reward": float(final["mean_reward"]),
            })

    return pd.DataFrame(rows)


def load_random_reward():

    final_baseline = ROOT / "results" / "final_random_baseline.csv"
    baseline = (
        final_baseline
        if final_baseline.exists()
        else ROOT / "results" / "random_baseline.csv"
    )
    random = pd.read_csv(baseline)
    return float(random["reward"].mean())


def plot_learning_curves(random_reward, configurations):

    fig, ax = plt.subplots(figsize=(10, 6))
    for config in configurations:
        df = load_evaluation_logs(config)
        grouped = df.groupby("step")["mean_reward"].agg(["mean", "std"])
        x = grouped.index.to_numpy()
        mean = grouped["mean"].to_numpy()
        std = grouped["std"].fillna(0).to_numpy()

        ax.plot(
            x, mean,
            color=COLORS[config],
            label=CONFIGS[config][0],
            linewidth=2,
        )
        ax.fill_between(
            x, mean - std, mean + std,
            color=COLORS[config],
            alpha=0.15,
        )

    ax.axhline(
        random_reward,
        color=COLORS["random"],
        linestyle="--",
        label="Random baseline",
    )
    ax.set_xlabel("Environment interactions")
    ax.set_ylabel("Mean evaluation reward")
    ax.set_title("Learning Curves Across Available Training Seeds")
    ax.legend()
    save_figure(fig, "01_learning_curves")


def plot_final_performance(summary, random_reward):

    order = summary.sort_values("mean_reward", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(order))
    bars = ax.bar(
        x,
        order["mean_reward"],
        yerr=order["reward_sd"],
        capsize=5,
        color=[COLORS[config] for config in order.index],
        width=0.65,
    )
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.axhline(
        random_reward,
        linestyle="--",
        color=COLORS["random"],
        linewidth=2,
        label=f"Random baseline ({random_reward:.2f})",
    )
    ax.set_xticks(x, [CONFIGS[config][0] for config in order.index])
    ax.set_ylabel("Mean episode reward")
    ax.set_title("Last Logged Evaluation by Training Seed")
    ax.set_ylim(
        0,
        (order["mean_reward"] + order["reward_sd"].fillna(0)).max() * 1.18,
    )
    ax.legend()
    save_figure(fig, "02_final_performance")


def plot_seed_comparison(final, random_reward, configurations):

    fig, ax = plt.subplots(figsize=(11, 6))
    width = 0.8 / len(configurations)
    x = np.arange(len(SEEDS))

    for i, config in enumerate(configurations):
        df = final[
            final["configuration"] == config
        ].sort_values("training_seed")
        offset = (i - (len(configurations) - 1) / 2) * width
        ax.bar(
            x + offset,
            df["mean_reward"],
            width,
            label=CONFIGS[config][0],
            color=COLORS[config],
        )

    ax.axhline(
        random_reward,
        linestyle="--",
        color=COLORS["random"],
        label="Random baseline",
    )
    ax.set_xticks(x, list(SEEDS))
    ax.set_xlabel("Training seed")
    ax.set_ylabel("Mean episode reward")
    ax.set_title("Last Logged Reward by Training Seed")
    ax.legend(ncol=2)
    save_figure(fig, "03_seed_comparison")


def plot_architecture_comparison(summary):

    configurations = [
        config for config in (
            "fact_v1",
            "fact_v2",
            "fact_v3",
            "spatial_v1",
            "spatial_v2",
        )
        if config in summary.index
    ]
    if not configurations:
        return

    order = summary.loc[configurations].sort_values("mean_reward")
    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(order))
    bars = ax.bar(
        x,
        order["mean_reward"],
        yerr=order["reward_sd"],
        capsize=5,
        color=[COLORS[config] for config in order.index],
        width=0.65,
    )
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_xticks(x, [CONFIGS[config][0] for config in order.index])
    ax.set_ylabel("Mean episode reward")
    ax.set_title("Fact V3 vs. Previous Fact and Spatial Agents")
    ax.set_ylim(
        0,
        (order["mean_reward"] + order["reward_sd"].fillna(0)).max() * 1.18,
    )
    save_figure(fig, "04_architecture_comparison")


def plot_runtime(training, configurations):

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, config in enumerate(configurations):
        group = training[training["configuration"] == config]
        runtimes = group["runtime_seconds"].to_numpy()
        jitter = np.linspace(-0.10, 0.10, len(runtimes))
        ax.scatter(
            i + jitter,
            runtimes,
            color=COLORS[config],
            s=60,
            alpha=0.85,
        )
        ax.hlines(
            np.median(runtimes),
            i - 0.25,
            i + 0.25,
            color="black",
            linewidth=2,
        )

    ax.set_xticks(
        range(len(configurations)),
        [CONFIGS[config][0] for config in configurations],
    )
    ax.set_yscale("log")
    ax.set_ylabel("Training runtime (seconds, log scale)")
    ax.set_title("Computational Efficiency Across Available Runs")
    save_figure(fig, "05_training_runtime")


def plot_parameter_comparison():

    configurations = list(CONFIGS)
    values = [PARAMETER_COUNTS[config] for config in configurations]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        np.arange(len(configurations)),
        values,
        color=[COLORS[config] for config in configurations],
        width=0.65,
    )
    ax.bar_label(
        bars,
        labels=[f"{count:,}" for count in values],
        padding=4,
    )
    ax.set_xticks(
        np.arange(len(configurations)),
        [CONFIGS[config][0] for config in configurations],
    )
    ax.set_ylabel("Trainable parameters")
    ax.set_title("Model Size Across Architectures")
    ax.set_ylim(0, max(values) * 1.15)
    save_figure(fig, "07_model_parameter_comparison")


def plot_fact_v3_independent_evaluation():

    path = ROOT / "results" / "final_evaluation_fact_v3.csv"
    if not path.exists():
        return

    evaluation = pd.read_csv(path)
    evaluation = evaluation[
        evaluation["configuration"] == "fact_v3"
    ].sort_values("training_seed")
    if evaluation.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        evaluation["training_seed"].astype(str),
        evaluation["mean_reward"],
        yerr=evaluation["std_reward"],
        capsize=5,
        color=COLORS["fact_v3"],
    )
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_xlabel("Training seed")
    ax.set_ylabel("Mean reward over 100 held-out episodes")
    ax.set_title("Fact V3 Independent Final Evaluation")
    save_figure(fig, "06_fact_v3_independent_evaluation")


def main():

    configurations = available_configurations()
    if not configurations:
        raise FileNotFoundError(
            "No complete five-seed evaluation logs were found."
        )

    random_reward = load_random_reward()
    final = load_last_evaluations(configurations)
    summary = final.groupby("configuration").agg(
        mean_reward=("mean_reward", "mean"),
        reward_sd=("mean_reward", "std"),
        mean_length=("mean_length", "mean"),
        length_sd=("mean_length", "std"),
        training_runs=("training_seed", "count"),
    )
    summary["relative_to_random"] = summary["mean_reward"] / random_reward

    training = load_training_summaries(configurations)
    training_summary = training.groupby("configuration").agg(
        mean_runtime=("runtime_seconds", "mean"),
        median_runtime=("runtime_seconds", "median"),
        runtime_sd=("runtime_seconds", "std"),
        mean_steps_per_second=("steps_per_second", "mean"),
        median_steps_per_second=("steps_per_second", "median"),
        best_training_reward=("best_reward", "mean"),
        final_training_reward=("final_reward", "mean"),
    )
    combined = summary.join(training_summary)
    combined.to_csv(OUTPUT / "final_results_summary.csv")
    training.to_csv(OUTPUT / "all_training_runs.csv", index=False)

    plot_learning_curves(random_reward, configurations)
    plot_final_performance(summary, random_reward)
    plot_seed_comparison(final, random_reward, configurations)
    plot_architecture_comparison(summary)
    plot_runtime(training, configurations)
    plot_parameter_comparison()
    plot_fact_v3_independent_evaluation()

    print("\n=== FINAL RESULTS ===")
    print(combined.round(3).to_string())
    print("\nRandom baseline:", round(random_reward, 3))
    print(f"\nFigures and tables saved to {OUTPUT}")


if __name__ == "__main__":
    main()
