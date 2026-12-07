from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


##This code was AI generated

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

SEEDS = range(42, 47)

CONFIGS = {
    "fact_v1": ("Fact V1", "archives/v1/results", "fact"),
    "fact_v2": ("Fact V2", "archives/v2/results", "fact"),
    "flat": ("Flat MLP", "results", "flat"),
    "spatial_v1": ("Spatial V1", "archives/v1/results", "spatial"),
    "spatial_v2": ("Spatial V2", "archives/v2/results", "spatial"),
}

COLORS = {
    "fact_v1": "#D97706",
    "fact_v2": "#FBBF24",
    "flat": "#16A34A",
    "spatial_v1": "#2563EB",
    "spatial_v2": "#60A5FA",
    "random": "#94A3B8",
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

    fig.savefig(
        OUTPUT / f"{name}.png",
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved {name}")


def load_evaluation_logs(config):

    label, directory, agent = CONFIGS[config]
    frames = []

    for seed in SEEDS:

        path = ROOT / directory / (
            f"{agent}_seed{seed}"
            "_steps500000_evaluation.csv"
        )

        df = pd.read_csv(path)
        df["training_seed"] = seed
        df["configuration"] = config

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def find_column(df, candidates):

    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"Expected one of {candidates}. "
        f"Found: {list(df.columns)}"
    )


def plot_learning_curves(random_reward):

    fig, ax = plt.subplots(figsize=(10, 6))

    for config in CONFIGS:

        df = load_evaluation_logs(config)

        step_col = find_column(
            df, ["step", "steps", "global_step", "total_steps"]
        )

        reward_col = find_column(
            df, ["mean_reward", "eval_mean_reward"]
        )

        grouped = df.groupby(step_col)[reward_col].agg(
            ["mean", "std"]
        )

        x = grouped.index.to_numpy()
        mean = grouped["mean"].to_numpy()
        std = grouped["std"].fillna(0).to_numpy()

        ax.plot(
            x, mean,
            color=COLORS[config],
            label=CONFIGS[config][0],
            linewidth=2
        )

        ax.fill_between(
            x, mean - std, mean + std,
            color=COLORS[config],
            alpha=0.15
        )

    ax.axhline(
        random_reward,
        color=COLORS["random"],
        linestyle="--",
        label="Random baseline"
    )

    ax.set_xlabel("Environment interactions")
    ax.set_ylabel("Mean evaluation reward")
    ax.set_title("Learning Curves Across Five Training Seeds")
    ax.legend()

    save_figure(fig, "01_learning_curves")


def plot_final_performance(summary, random_reward):

    order = summary.sort_values(
        "mean_reward", ascending=False
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(order))

    bars = ax.bar(
        x,
        order["mean_reward"],
        yerr=order["reward_sd"],
        capsize=5,
        color=[COLORS[c] for c in order.index],
        width=0.65
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4
    )

    ax.axhline(
        random_reward,
        linestyle="--",
        color=COLORS["random"],
        linewidth=2,
        label=f"Random baseline ({random_reward:.2f})"
    )

    ax.set_xticks(
        x, [CONFIGS[c][0] for c in order.index]
    )

    ax.set_ylabel("Mean episode reward")
    ax.set_title("Independent Final Evaluation")
    ax.set_ylim(
        0,
        (order["mean_reward"] + order["reward_sd"]).max() * 1.18
    )
    ax.legend()

    save_figure(fig, "02_final_performance")


def plot_seed_comparison(final, random_reward):

    fig, ax = plt.subplots(figsize=(11, 6))

    width = 0.15
    x = np.arange(len(SEEDS))

    for i, config in enumerate(CONFIGS):

        df = final[
            final["configuration"] == config
        ].sort_values("training_seed")

        ax.bar(
            x + (i - 2) * width,
            df["mean_reward"],
            width,
            label=CONFIGS[config][0],
            color=COLORS[config]
        )

    ax.axhline(
        random_reward,
        linestyle="--",
        color=COLORS["random"],
        label="Random baseline"
    )

    ax.set_xticks(x, list(SEEDS))
    ax.set_xlabel("Training seed")
    ax.set_ylabel("Mean episode reward")
    ax.set_title("Performance Consistency Across Seeds")
    ax.legend(ncol=2)

    save_figure(fig, "03_seed_comparison")


def plot_architecture_comparison(summary):

    fig, ax = plt.subplots(figsize=(8, 6))

    x = np.arange(2)
    width = 0.32

    for i, version in enumerate(["v1", "v2"]):

        configs = [
            f"fact_{version}",
            f"spatial_{version}"
        ]

        means = [
            summary.loc[c, "mean_reward"]
            for c in configs
        ]

        stds = [
            summary.loc[c, "reward_sd"]
            for c in configs
        ]

        bars = ax.bar(
            x + (i - 0.5) * width,
            means,
            width,
            yerr=stds,
            capsize=5,
            label=version.upper(),
            color=["#334155", "#94A3B8"][i]
        )

        ax.bar_label(bars, fmt="%.2f", padding=4)

    ax.set_xticks(x, ["Fact MLP", "Spatial CNN"])
    ax.set_ylabel("Mean episode reward")
    ax.set_title("Original vs. Redesigned Architectures")
    ax.set_ylim(
        0,
        (summary["mean_reward"] + summary["reward_sd"]).max() * 1.18
    )
    ax.legend()

    save_figure(fig, "04_architecture_comparison")


def load_training_summaries():

    frames = []

    for config, (_, directory, agent) in CONFIGS.items():

        path = ROOT / directory / (
            "experiment_summary_500000.csv"
        )

        df = pd.read_csv(path)

        df = df[df["agent"] == agent].copy()
        df["configuration"] = config

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def plot_runtime(training):

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, config in enumerate(CONFIGS):

        group = training[
            training["configuration"] == config
        ]

        runtimes = group["runtime_seconds"].to_numpy()

        jitter = np.linspace(-0.10, 0.10, len(runtimes))

        ax.scatter(
            i + jitter,
            runtimes,
            color=COLORS[config],
            s=60,
            alpha=0.85
        )

        median = np.median(runtimes)

        ax.hlines(
            median,
            i - 0.25,
            i + 0.25,
            color="black",
            linewidth=2
        )

    ax.set_xticks(
        range(len(CONFIGS)),
        [CONFIGS[c][0] for c in CONFIGS]
    )

    ax.set_yscale("log")
    ax.set_ylabel("Training runtime (seconds, log scale)")
    ax.set_title("Computational Efficiency Across Training Runs")

    save_figure(fig, "05_training_runtime")


def main():

    final = pd.read_csv(
        ROOT / "results/final_evaluation.csv"
    )

    random = pd.read_csv(
        ROOT / "results/final_random_baseline.csv"
    )

    random_reward = random["reward"].mean()

    assert len(final) == 25
    assert len(random) == 100

    summary = final.groupby("configuration").agg(
        mean_reward=("mean_reward", "mean"),
        reward_sd=("mean_reward", "std"),
        mean_length=("mean_length", "mean"),
        length_sd=("mean_length", "std"),
        parameters=("parameters", "first"),
        training_runs=("training_seed", "count")
    )

    summary["relative_to_random"] = (
        summary["mean_reward"] / random_reward
    )

    summary["evaluation_episodes"] = (
        summary["training_runs"] * 100
    )

    training = load_training_summaries()

    training_summary = training.groupby(
        "configuration"
    ).agg(
        mean_runtime=("runtime_seconds", "mean"),
        median_runtime=("runtime_seconds", "median"),
        runtime_sd=("runtime_seconds", "std"),
        mean_steps_per_second=("steps_per_second", "mean"),
        median_steps_per_second=("steps_per_second", "median"),
        best_training_reward=("best_reward", "mean"),
        final_training_reward=("final_reward", "mean")
    )

    combined = summary.join(training_summary)
    combined.to_csv(
        OUTPUT / "final_results_summary.csv"
    )
    training.to_csv(
        OUTPUT / "all_training_runs.csv",
        index=False
    )
    plot_learning_curves(random_reward)
    plot_final_performance(summary, random_reward)
    plot_seed_comparison(final, random_reward)
    plot_architecture_comparison(summary)
    plot_runtime(training)

    print("\n=== FINAL RESULTS ===")
    print(combined.round(3).to_string())

    print("\nRandom baseline:", round(random_reward, 3))
    print(f"\nAll figures and tables saved to {OUTPUT}")


if __name__ == "__main__":
    main()
