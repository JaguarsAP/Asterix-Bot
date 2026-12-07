import numpy as np

from src.environment import AsterixEnvironment
from src.observations import (
    FACT_ACTION_FEATURES,
    FACT_FEATURE_SIZE,
    FACT_GLOBAL_FEATURES,
    FACT_LANE_FEATURES,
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

    print("Global features:", facts[:FACT_GLOBAL_FEATURES])
    lane_start = FACT_GLOBAL_FEATURES
    lane_end = lane_start + 8 * FACT_LANE_FEATURES
    print("Lane features:")
    print(facts[lane_start:lane_end].reshape(8, FACT_LANE_FEATURES))

    # Verify dimensions
    assert spatial.shape == (4, 10, 10)
    assert facts.shape == (FACT_FEATURE_SIZE,)

    # Verify direction and player-relative geometry for both entity types.
    test_state = np.zeros((10, 10, 4), dtype=np.float32)
    test_state[5, 4, 0] = 1.0
    test_state[2, 7, 1] = 1.0
    test_state[2, 8, 2] = 1.0
    test_state[7, 8, 3] = 1.0
    test_state[7, 7, 2] = 1.0

    test_facts = fact_observation(test_state)
    enemy_lane_start = FACT_GLOBAL_FEATURES + FACT_LANE_FEATURES
    enemy_lane_features = test_facts[
        enemy_lane_start:enemy_lane_start + FACT_LANE_FEATURES
    ]

    assert np.allclose(
        enemy_lane_features,
        [
            1.0, 0.0, 7 / 9.0, -1.0, 3 / 9.0, 3 / 9.0,
            -3 / 7.0, 3 / 7.0, 1.0, 2 / 9.0,
        ]
    )

    action_start = FACT_GLOBAL_FEATURES + 8 * FACT_LANE_FEATURES
    no_op_features = test_facts[
        action_start:action_start + FACT_ACTION_FEATURES
    ]
    assert np.allclose(
        no_op_features,
        [6 / 16, 5 / 16, 6 / 16, 7 / 16, 0.0]
    )

    # At spawn edges the trail is off-board, so infer its direction.
    edge_state = np.zeros((10, 10, 4), dtype=np.float32)
    edge_state[5, 5, 0] = 1.0
    edge_state[2, 0, 1] = 1.0
    edge_state[7, 9, 3] = 1.0
    edge_facts = fact_observation(edge_state)
    left_edge_lane = edge_facts[
        FACT_GLOBAL_FEATURES + FACT_LANE_FEATURES:
        FACT_GLOBAL_FEATURES + 2 * FACT_LANE_FEATURES
    ]
    right_edge_lane = edge_facts[
        FACT_GLOBAL_FEATURES + 6 * FACT_LANE_FEATURES:
        FACT_GLOBAL_FEATURES + 7 * FACT_LANE_FEATURES
    ]
    assert left_edge_lane[3] == 1.0
    assert right_edge_lane[3] == -1.0

    print("\n=== Random Gameplay Test ===")

    for step in range(1000):

        action = rng.integers(env.get_num_actions())

        state, reward, terminated = env.step(action)

        spatial = spatial_observation(state)
        facts = fact_observation(state)

        assert spatial.shape == (4, 10, 10)
        assert facts.shape == (FACT_FEATURE_SIZE,)

        assert np.isfinite(spatial).all()
        assert np.isfinite(facts).all()

        # Print a few example states
        if step in [20, 50, 100]:

            print(f"\nStep {step}")
            print("Player:", facts[:2])
            print("Lane facts:")
            print(facts[lane_start:lane_end].reshape(8, FACT_LANE_FEATURES))

        if terminated:
            state = env.reset()

    print("\nALL OBSERVATION TESTS PASSED")


if __name__ == "__main__":
    main()