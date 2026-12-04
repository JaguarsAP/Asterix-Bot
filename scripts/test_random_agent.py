import numpy as np

from src.environment import AsterixEnvironment


def main():
    rewards = []
    lengths = []
    rng = np.random.default_rng(42)

    for episode in range(1000):
        env = AsterixEnvironment(
            seed=10000 + episode,
            render=False
        )

        env.reset()
        terminated = False

        while not terminated and env.episode_steps < 10000:
            action = int(rng.integers(env.get_num_actions()))
            _, reward, terminated = env.step(action)

        rewards.append(env.episode_reward)
        lengths.append(env.episode_steps)

    print("=== RANDOM AGENT ===")
    print(f"Mean reward: {np.mean(rewards):.3f}")
    print(f"Std reward: {np.std(rewards):.3f}")
    print(f"Median reward: {np.median(rewards):.3f}")
    print(f"Max reward: {np.max(rewards):.3f}")
    print(f"Mean length: {np.mean(lengths):.3f}")


if __name__ == "__main__":
    main()
