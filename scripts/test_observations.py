import numpy as np

from src.environment import AsterixEnvironment
from src.observations import (
    spatial_observation,
    fact_observation
)


def main():

    env = AsterixEnvironment(seed=42)
    rng = np.random.default_rng(42)

    state = env.reset()

    spatial = spatial_observation(state)
    facts = fact_observation(state)

    print("=== Initial Observation ===")

    print("Original shape:", state.shape)

    print("Spatial shape:", spatial.shape)
    print("Spatial dtype:", spatial.dtype)

    print("Fact shape:", facts.shape)
    print("Fact dtype:", facts.dtype)

    print("Player coordinates:", facts[:2])

    print("Entity features:")
    print(facts[2:].reshape(8, 6))

    # Verify dimensions
    assert spatial.shape == (4, 10, 10)
    assert facts.shape == (50,)

    # Verify both entity types are represented in the same row.
    test_state = np.zeros((10, 10, 4), dtype=np.float32)
    test_state[5, 4, 0] = 1.0
    test_state[2, 3, 1] = 1.0
    test_state[2, 6, 2] = 1.0
    test_state[2, 8, 3] = 1.0

    test_facts = fact_observation(test_state)
    row_features = test_facts[2 + (2 - 1) * 6:2 + 2 * 6]

    assert np.allclose(
        row_features,
        [1.0, 3 / 9.0, -1.0, 1.0, 8 / 9.0, 1.0]
    )

    print("\n=== Random Gameplay Test ===")

    for step in range(1000):

        action = rng.integers(env.get_num_actions())

        state, reward, terminated = env.step(action)

        spatial = spatial_observation(state)
        facts = fact_observation(state)

        assert spatial.shape == (4, 10, 10)
        assert facts.shape == (50,)

        assert np.isfinite(spatial).all()
        assert np.isfinite(facts).all()

        # Print a few example states
        if step in [20, 50, 100]:

            print(f"\nStep {step}")
            print("Player:", facts[:2])
            print("Entities:")
            print(facts[2:].reshape(8, 6))

        if terminated:
            state = env.reset()

    print("\nALL OBSERVATION TESTS PASSED")


if __name__ == "__main__":
    main()