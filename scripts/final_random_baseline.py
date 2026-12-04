import csv
import numpy as np

from src.environment import AsterixEnvironment


def main():

    rng = np.random.default_rng(42)
    rows = []

    for seed in range(20000, 20100):

        env = AsterixEnvironment(
            seed=seed,
            render=False
        )

        env.reset()
        terminated = False

        while not terminated and env.episode_steps < 10000:

            action = int(rng.integers(0, 5))

            _, reward, terminated = env.step(action)

        rows.append({
            "evaluation_seed": seed,
            "reward": env.episode_reward,
            "length": env.episode_steps
        })

    rewards = [row["reward"] for row in rows]
    lengths = [row["length"] for row in rows]

    print("=== FINAL RANDOM BASELINE ===")
    print(f"Mean reward: {np.mean(rewards):.3f}")
    print(f"Reward SD: {np.std(rewards):.3f}")
    print(f"Median reward: {np.median(rewards):.3f}")
    print(f"Mean length: {np.mean(lengths):.3f}")

    with open(
        "results/final_random_baseline.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
